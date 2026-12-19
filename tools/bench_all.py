#!/usr/bin/env python3
"""Run the Rust vs Fortran criterion benchmarks one routine at a time, each under a
time limit, so one slow or hanging routine costs only its own results.

    python3 tools/bench_all.py [--timeout SECONDS] [--only a,b,c] [--skip-done]

Builds rlicot-ref's `rust_vs_fortran` bench once, then runs its binary with the
filter `^<routine>/` for every Case. Criterion writes to $CARGO_TARGET_DIR/criterion
(else target/criterion), where tools/bench_report.py reads it. Routines that time
out or fail are listed at the end and in <criterion>/bench_all_failures.txt.

Purpose: Fill in the benchmark data for every Case without one hang stopping the whole run.
Rationale: A single criterion run over all Cases stops at the first routine that never returns.
Assumptions: Case names are registered as `name: "<routine>"` in rlicot-ref/src/cases*.rs.
Constraints: Standard library only; quick criterion settings chosen in the plan.
Reference: Req: SRS-VERIF-002, plans/20261219_114226_benchmark-report-page.md
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_report import ROOT, case_names  # noqa: E402

QUICK = ["--warm-up-time", "0.5", "--measurement-time", "1", "--sample-size", "10", "--noplot"]


def bench_binary():
    """Build the bench once and return its executable path from cargo's JSON messages."""
    out = subprocess.run(
        ["cargo", "bench", "-p", "rlicot-ref", "--bench", "rust_vs_fortran", "--no-run",
         "--message-format=json"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("executable") \
                and msg["target"]["name"] == "rust_vs_fortran":
            return msg["executable"]
    raise SystemExit("rust_vs_fortran bench executable not found")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--timeout", type=float, default=600, help="seconds per routine (default 600)")
    ap.add_argument("--only", help="comma-separated routine names")
    ap.add_argument("--skip-done", action="store_true", help="skip routines that already have criterion data")
    args = ap.parse_args()

    criterion = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "criterion"
    names = sorted(args.only.split(",") if args.only else case_names())
    if args.skip_done:
        names = [n for n in names if not (criterion / n).is_dir()]
    exe = bench_binary()

    failures = []
    for i, name in enumerate(names, 1):
        start = time.monotonic()
        try:
            r = subprocess.run([exe, "--bench", *QUICK, f"^{name}/"], cwd=ROOT / "rlicot-ref",
                               capture_output=True, text=True, timeout=args.timeout)
            status = "ok" if r.returncode == 0 else f"exit {r.returncode}"
        except subprocess.TimeoutExpired:
            status = f"timeout after {args.timeout:.0f} s"
        if status != "ok":
            failures.append(f"{name}: {status}")
        print(f"[{i}/{len(names)}] {name}: {status} ({time.monotonic() - start:.0f} s)", flush=True)

    criterion.mkdir(parents=True, exist_ok=True)
    (criterion / "bench_all_failures.txt").write_text("".join(f + "\n" for f in failures))
    print(f"{len(names) - len(failures)} of {len(names)} routines benchmarked; failures: {failures or 'none'}")


if __name__ == "__main__":
    main()
