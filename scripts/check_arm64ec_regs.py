#!/usr/bin/env python3
"""Phase 0.4 CI Gate: ARM64EC Forbidden-Register Scanner.

Disassembles one or more COFF .obj / .aot.dll files with `llvm-objdump -d`
and asserts ZERO occurrences of forbidden ARM64EC registers:
  - GPRs: x13, x14, x23, x24, x28 (and w13, w14, w23, w24, w28)
  - SIMD/FP: v16..v31, q16..q31, d16..d31, s16..s31, h16..h31, b16..b31

Exits 0 if clean, 1 with exact symbol/RVA/instruction diagnostics on any violation.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

FORBIDDEN_REG_RE = re.compile(
    r"\b(?:[xw](?:13|14|23|24|28)|[vqdshb](?:1[6-9]|2[0-9]|3[01]))\b",
    re.IGNORECASE,
)

INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(\S+)(?:\s+(.*))?$")
SYM_HDR_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")


def resolve_objdump(explicit: str | None) -> str:
    if explicit:
        return explicit
    mingw = os.environ.get("CROSS86_LLVM_MINGW")
    if mingw:
        cand = Path(mingw) / "bin" / "llvm-objdump"
        if cand.is_file():
            return str(cand)
    found = shutil.which("llvm-objdump")
    if found:
        return found
    sys.stderr.write(
        "ERROR: llvm-objdump not found. Set CROSS86_LLVM_MINGW or add llvm-objdump to PATH.\n"
    )
    sys.exit(2)


def strip_annotations(operands: str) -> str:
    # Remove trailing // comments and <symbol> annotations so symbol names like
    # <func_v16> do not trigger false positives.
    s = operands.split("//", 1)[0]
    s = re.sub(r"<[^>]*>", "", s)
    return s


def scan_binary(objdump: str, path: Path, max_report: int) -> tuple[int, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    proc = subprocess.run(
        [objdump, "-d", "--no-show-raw-insn", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"llvm-objdump failed on {path}: {proc.stderr.strip()}")

    cur_sec = ""
    cur_sym = "<unknown>"
    scanned_insns = 0
    violations: list[str] = []

    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if line.startswith("Disassembly of section "):
            cur_sec = line[len("Disassembly of section ") :].rstrip(":")
            continue
        m_sym = SYM_HDR_RE.match(line)
        if m_sym:
            cur_sym = m_sym.group(1)
            continue
        # Only scan code/trampoline sections (.text, .text$*, .c86tramp, etc.)
        if not (cur_sec.startswith(".text") or "tramp" in cur_sec.lower()):
            continue
        # Skip inline constant literal pools emitted by aot-jit inside .text
        if cur_sym.startswith("__c86_litpool_"):
            continue
        m_insn = INSN_LINE_RE.match(line)
        if not m_insn:
            continue
        addr, mnem, ops = m_insn.group(1), m_insn.group(2), m_insn.group(3) or ""
        if mnem.startswith(".") or mnem.startswith("udf"):
            continue
        scanned_insns += 1
        clean_ops = strip_annotations(ops)
        hits = FORBIDDEN_REG_RE.findall(clean_ops)
        if hits:
            if len(violations) < max_report:
                violations.append(
                    f"  {path.name} [{cur_sec}] {cur_sym} @ 0x{addr}: {mnem} {ops}  [forbidden: {', '.join(hits)}]"
                )
            else:
                violations.append("")

    return scanned_insns, violations


def main() -> int:
    ap = argparse.ArgumentParser(description="ARM64EC forbidden-register CI validator")
    ap.add_argument("files", nargs="+", help="COFF .obj or .aot.dll files to scan")
    ap.add_argument("--objdump", default=None, help="Explicit path to llvm-objdump")
    ap.add_argument(
        "--max-report",
        type=int,
        default=30,
        help="Maximum violations to print per file",
    )
    args = ap.parse_args()

    objdump = resolve_objdump(args.objdump)
    total_insns = 0
    total_violations = 0

    for f in args.files:
        p = Path(f)
        try:
            insns, viols = scan_binary(objdump, p, args.max_report)
        except Exception as exc:
            sys.stderr.write(f"ERROR: {exc}\n")
            return 2
        total_insns += insns
        if viols:
            total_violations += len(viols)
            sys.stderr.write(
                f"FAIL: {p} has {len(viols)} forbidden ARM64EC register instruction(s) "
                f"(scanned {insns} insns):\n"
            )
            for v in viols:
                if v:
                    sys.stderr.write(v + "\n")
            if len(viols) > args.max_report:
                sys.stderr.write(
                    f"  ... ({len(viols) - args.max_report} more omitted)\n"
                )
        else:
            print(f"PASS: {p} — 0 forbidden ARM64EC registers across {insns} instructions")

    if total_violations > 0:
        sys.stderr.write(
            f"\nARM64EC FORBIDDEN-REGISTER GATE FAILED: {total_violations} violation(s) "
            f"across {total_insns} instructions.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
