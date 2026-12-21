#!/usr/bin/env python3
"""Compare Telvax with Python baselines on the same CSV.

    python3 benchmarks/kaggle/compare.py --rows 100000 --telvax ./target/release/telvax

The stdlib baseline always runs. When pandas is installed (it is, in a Kaggle Notebook) a pandas
baseline is timed too. The companion notebook runs the same program there, on Kaggle hardware.
"""

import argparse
import csv
import random
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "benchmarks" / "kaggle" / "data.csv"
PROGRAM = ROOT / "benchmarks" / "kaggle" / "ingest.tvx"


def generate(rows: int, seed: int) -> None:
    rng = random.Random(seed)
    with DATA.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "age", "income", "label"])
        for i in range(rows):
            w.writerow([i, rng.randint(18, 70), round(rng.uniform(20000, 150000), 2), rng.choice(['True', 'False'])])


def python_baseline() -> float:
    total = 0.0
    count = 0
    with DATA.open(newline="") as fh:
        for row in csv.DictReader(fh):
            total += float(row["income"])
            count += 1
    return total / count


def pandas_baseline() -> float:
    import pandas as pd

    return pd.read_csv(DATA)["income"].mean()


def telvax_run(telvax: str) -> float:
    out = subprocess.run(
        [telvax, "run", str(PROGRAM), "main"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return float(out.stdout.strip().splitlines()[-1])


def measure(fn, runs: int) -> tuple[float, float, float]:
    """One discarded warm-up, then `runs` timed calls (median, min, max).

    The same pattern as benchmarks/fruit-classification/benchmark.py: a single
    measurement is too noisy for a small margin, so both the table and the
    report say what the spread was.
    """
    fn()  # discarded warm-up
    times = []
    for i in range(runs):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"  run {i + 1}/{runs}: {elapsed * 1000:.1f} ms", flush=True)
    return statistics.median(times), min(times), max(times)


def report(name: str, stats: tuple[float, float, float], runs: int) -> None:
    median, low, high = stats
    print(
        f"{name}: median {median * 1000:.1f} ms, "
        f"min {low * 1000:.1f} ms, max {high * 1000:.1f} ms "
        f"({runs} runs after one discarded warm-up)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--telvax", default=str(ROOT / "target" / "release" / "telvax"))
    args = ap.parse_args()

    generate(args.rows, args.seed)
    print(f"Rows: {args.rows:,} (one discarded warm-up, {args.runs} measured runs per side)")
    py = measure(python_baseline, args.runs)
    report("Python (stdlib)", py, args.runs)
    tv = measure(lambda: telvax_run(args.telvax), args.runs)
    report("Telvax", tv, args.runs)
    print("| Rows | Python (stdlib) | Telvax | Speedup |")
    print("|---:|---:|---:|---:|")
    print(f"| {args.rows} | {py[0]*1000:.1f} ms | {tv[0]*1000:.1f} ms | {py[0]/tv[0]:.2f}x |")

    try:
        import pandas  # noqa: F401
    except ImportError:
        pass
    else:
        pd = measure(pandas_baseline, args.runs)
        report("pandas", pd, args.runs)
        print(f"| {args.rows} | {pd[0]*1000:.1f} ms (pandas) | {tv[0]*1000:.1f} ms | {pd[0]/tv[0]:.2f}x |")

    print(f"\nmean income: python={python_baseline():.4f} telvax={telvax_run(args.telvax):.4f}")


if __name__ == "__main__":
    main()
