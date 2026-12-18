#!/usr/bin/env python3
"""Verify ARM64EC Wine/Hangover runner stdout against native x86-64 oracle.json.

Used when native x86-64 oracle execution + LLVM AOT compilation (`--prepare-only`)
runs on an x86-64 host and `fuzz_aot_runner.exe` runs natively on an ARM64 host.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify aot_diff_fuzz runner output against oracle.json.")
    ap.add_argument("--work-dir", required=True, help="Directory containing oracle.json, .ll, and .obj")
    ap.add_argument("--stdout-file", required=True, help="Captured stdout from fuzz_aot_runner.exe")
    ap.add_argument("--fail-dump-dir", default=None, help="Directory to write fail_*.json on mismatch")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    oracle = json.loads((work_dir / "oracle.json").read_text())
    cases = {c["slot"]: c for c in oracle["cases"]}
    total = len(cases)

    stdout_text = Path(args.stdout_file).read_text(errors="replace")
    passed = 0
    failed = 0
    seen = 0

    for line in stdout_text.splitlines():
        if not line.startswith("RES "):
            continue
        toks = line[4:].split()
        if len(toks) < 3 + 15 + 16:
            continue

        slot = int(toks[0])
        aot_fl = int(toks[1], 16)
        aot_mh = int(toks[2], 16)
        aot_gpr = [int(toks[3 + r], 16) for r in range(15)]
        aot_xmm = []
        for r in range(16):
            lo, hi = toks[18 + r].split(":")
            aot_xmm.append([int(lo, 16), int(hi, 16)])
        seen += 1

        c = cases[slot]
        nat_gpr = [int(v, 16) for v in c["gpr"]]
        nat_xmm = [[int(p[0], 16), int(p[1], 16)] for p in c["xmm"]]
        nat_fl = int(c["rflags"])
        nat_mh = int(c["mem_hash"], 16)
        mask = int(c["check_flags_mask"])

        diffs = []
        for r in range(15):
            if r == 4:
                continue  # skip rsp
            if c["category"] == "rep_str" and r in (6, 7):
                continue  # rsi/rdi hold buffer pointers
            if nat_gpr[r] != aot_gpr[r]:
                diffs.append(f"gpr[{r}]: native=0x{nat_gpr[r]:016x} aot=0x{aot_gpr[r]:016x}")

        for r in range(16):
            if nat_xmm[r] != aot_xmm[r]:
                diffs.append(
                    f"xmm[{r}]: native=(0x{nat_xmm[r][0]:016x},0x{nat_xmm[r][1]:016x}) "
                    f"aot=(0x{aot_xmm[r][0]:016x},0x{aot_xmm[r][1]:016x})"
                )

        n_fl = nat_fl & mask
        a_fl = aot_fl & mask
        if n_fl != a_fl:
            diffs.append(f"flags(mask=0x{mask:x}): native=0x{n_fl:x} aot=0x{a_fl:x}")

        if c["uses_scratch_mem"] and nat_mh != aot_mh:
            diffs.append(f"scratch_mem_hash: native=0x{nat_mh:016x} aot=0x{aot_mh:016x}")

        if not diffs:
            passed += 1
        else:
            failed += 1
            print(f"FAIL [{c['category']} / {c['name']}]: {'; '.join(diffs)}", file=sys.stderr)
            if args.fail_dump_dir:
                ddir = Path(args.fail_dump_dir)
                ddir.mkdir(parents=True, exist_ok=True)
                fail_obj = {
                    "name": c["name"],
                    "category": c["category"],
                    "rva": c["rva"],
                    "fn_name": f"c86_fuzz_{c['ci']}",
                    "x86_hex": c["x86_hex"],
                    "pre_opt_ll": str(work_dir / "fuzz_module.ll"),
                    "post_opt_ll": str(work_dir / "fuzz_module_opt.ll"),
                    "obj_path": str(work_dir / "fuzz_aot.obj"),
                    "diffs": diffs,
                }
                (ddir / f"fail_{c['name']}.json").write_text(json.dumps(fail_obj, indent=2) + "\n")

    print(
        f"AOT_DIFF_FUZZ SUMMARY: seen={seen}/{total} pass={passed} fail={failed} "
        f"(targeted={oracle['targeted']}, random={oracle['random']}, x86_insns={oracle['x86_insns']})"
    )
    return 1 if (failed > 0 or seen != total) else 0


if __name__ == "__main__":
    sys.exit(main())
