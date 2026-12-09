"""Compare the two halves of each feature benchmark.

Usage: python3 benchmarks/features/compare.py [--telvax target/release/telvax] [--n 20000] [--check]

One discarded run, then the median of 5, following benchmarks/ports/README.md.
`--check` fails when Telvax is not at least 5% faster, the ports' definition of faster.
"""

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = [
    ("set", "set_work", "set.tvx", "set.py"),
    ("set-bulk", "set_bulk_work", "set-bulk.tvx", "set-bulk.py"),
    ("time", "time_work", "time.tvx", "time.py"),
]


def measure(cmd, n, runs=5):
    values = []
    out = None
    for i in range(runs + 1):
        start = time.perf_counter()
        proc = subprocess.run(cmd + [str(n)], capture_output=True, text=True, check=True)
        elapsed = time.perf_counter() - start
        if i == 0:
            continue  # discarded run: imports, page faults, lazy init
        values.append(elapsed)
        out = proc.stdout.strip()
    return statistics.median(values), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telvax", default=str(HERE.parent.parent / "target/release/telvax"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    status = 0
    print(f"n = {args.n}, median of 5 after one discarded run")
    print(f"{'workload':10} {'python':>10} {'telvax':>10} {'speedup':>9}  ok")
    for name, fn, tvx, py in CASES:
        telvax, out_t = measure([args.telvax, "run", str(HERE / tvx), fn], args.n)
        python, out_p = measure([sys.executable, str(HERE / py)], args.n)
        same = out_t == out_p
        speedup = python / telvax
        ok = same and (not args.check or speedup >= 1.05)
        if not ok:
            status = 1
        print(
            f"{name:10} {python * 1000:9.1f}ms {telvax * 1000:9.1f}ms "
            f"{speedup:8.2f}x  {'yes' if ok else 'no'}"
        )
        if not same:
            print(f"  checksum differs: telvax={out_t!r} python={out_p!r}")
    return status


if __name__ == "__main__":
    sys.exit(main())
