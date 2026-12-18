#!/usr/bin/env python3
"""Phase 0.4: Automated O(log N) Guest-RVA Bisector for cross86_aot.

Uses `cross86_aot --bisect-range=LO..HI` (and `--only-rva=0x...` to confirm)
to automatically isolate a single offending guest RVA in a PE binary.

Example:
  python3 scripts/bisect_aot_rva.py \
    --aot-bin $CARGO_TARGET_DIR/release/cross86_aot \
    --pe /path/to/app.exe \
    --out-dll /path/to/app.exe.aot.dll \
    --lo 0x1000 --hi 0x50000 \
    --test-cmd "CROSS86_AOT_STRICT=1 $CROSS86_HANGOVER_RUNNER /tmp/app.exe"
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def parse_hex(s: str) -> int:
    return int(s.strip(), 16)


def run_build_and_test(
    aot_bin: str,
    pe: str,
    out_dll: str,
    filter_flag: str,
    extra_aot_args: list[str],
    test_cmd: str,
    verbose: bool,
) -> bool:
    """Compile with `filter_flag` and run `test_cmd`. Returns True on PASS, False on FAIL."""
    cmd = [aot_bin, pe, out_dll, filter_flag, *extra_aot_args]
    if verbose:
        print(f"  [build] {' '.join(cmd)}", flush=True)
    b = subprocess.run(cmd, capture_output=not verbose, text=True, check=False)
    if b.returncode != 0:
        sys.stderr.write(
            f"  [build ERROR] rc={b.returncode} for {filter_flag}\n"
            + (b.stderr or "")
        )
        return False
    if verbose:
        print(f"  [test]  {test_cmd}", flush=True)
    t = subprocess.run(test_cmd, shell=True, capture_output=not verbose, text=True, check=False)
    return t.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="O(log N) AOT guest-RVA bisector")
    ap.add_argument("--aot-bin", required=True, help="Path to cross86_aot binary")
    ap.add_argument("--pe", required=True, help="Path to input x86-64 PE binary")
    ap.add_argument("--out-dll", required=True, help="Output .aot.dll path")
    ap.add_argument("--lo", required=True, help="Inclusive lower RVA bound (hex, e.g. 0x1000)")
    ap.add_argument("--hi", required=True, help="Inclusive upper RVA bound (hex, e.g. 0x50000)")
    ap.add_argument(
        "--test-cmd",
        required=True,
        help="Shell command to verify the built .aot.dll (exit 0 = PASS, non-zero = FAIL)",
    )
    ap.add_argument(
        "--extra-aot-args",
        default="",
        help="Additional flags passed to cross86_aot (e.g. '--max-funcs=500 --shards=4')",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    lo = parse_hex(args.lo)
    hi = parse_hex(args.hi)
    if lo > hi:
        sys.stderr.write(f"ERROR: --lo ({lo:#x}) > --hi ({hi:#x})\n")
        return 2
    extra = shlex.split(args.extra_aot_args) if args.extra_aot_args else []

    print(f"=== AOT RVA Bisect: range {lo:#x}..{hi:#x} ===", flush=True)
    # 1. Confirm full range actually fails
    if run_build_and_test(
        args.aot_bin,
        args.pe,
        args.out_dll,
        f"--bisect-range={lo:#x}..{hi:#x}",
        extra,
        args.test_cmd,
        args.verbose,
    ):
        print(f"PASS on full range {lo:#x}..{hi:#x} — nothing to bisect!")
        return 0

    step = 0
    while lo < hi:
        step += 1
        mid = lo + (hi - lo) // 2
        print(f"[step {step}] testing lower half {lo:#x}..{mid:#x} ...", flush=True)
        passed = run_build_and_test(
            args.aot_bin,
            args.pe,
            args.out_dll,
            f"--bisect-range={lo:#x}..{mid:#x}",
            extra,
            args.test_cmd,
            args.verbose,
        )
        if passed:
            print(f"  -> PASS (culprit is in upper half {mid + 1:#x}..{hi:#x})", flush=True)
            lo = mid + 1
        else:
            print(f"  -> FAIL (culprit is in lower half {lo:#x}..{mid:#x})", flush=True)
            hi = mid

    print(f"\n=== Bisection converged to single RVA: {lo:#x} ===", flush=True)
    print(f"Confirming with --only-rva={lo:#x} ...", flush=True)
    solo_pass = run_build_and_test(
        args.aot_bin,
        args.pe,
        args.out_dll,
        f"--only-rva={lo:#x}",
        extra,
        args.test_cmd,
        args.verbose,
    )
    if not solo_pass:
        print(f"CONFIRMED CULPRIT: guest RVA {lo:#x} fails in isolation!")
        return 1
    else:
        print(
            f"NOTE: {lo:#x} passed alone — failure may require a multi-function interaction "
            f"(try --exclude-rva={lo:#x} on the original range)."
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
