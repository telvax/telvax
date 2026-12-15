"""Differential table benchmark: pandas and Python stdlib halves.

Generates the same CSV the Telvax JIT/interpreter benchmark reads, then times the two Python
implementations. Median of 5 after one discarded run, as in benchmarks/features/compare.py.
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

N = 200_000


def generate(path: Path, n: int = N) -> None:
    regions = ["north", "south", "east", "west"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "region", "units", "price"])
        for i in range(n):
            w.writerow([i, regions[i % 4], i % 97, round(1.0 + (i % 31) * 0.25, 2)])


def timed(fn, runs: int = 6):
    samples = []
    for i in range(runs):
        start = time.perf_counter()
        fn()
        ms = (time.perf_counter() - start) * 1000
        if i:
            samples.append(ms)
    return statistics.median(samples), samples


def pandas_work(path: Path):
    import pandas as pd

    df = pd.read_csv(path)
    profile = []
    for col in df.columns:
        profile.append((col, len(df), int(df[col].isna().sum()), sorted(df[col].dropna().unique().tolist())))
    grouped = df.groupby("region", as_index=False).agg(units_sum=("units", "sum"), price_mean=("price", "mean"))
    assert len(grouped) == 4
    return profile


def stdlib_work(path: Path):
    rows = list(csv.DictReader(path.open()))
    profile = []
    for col in rows[0]:
        values = [r[col] for r in rows if r[col] != ""]
        profile.append((col, len(rows), len(rows) - len(values), sorted(set(values))))
    groups = {}
    for r in rows:
        g = groups.setdefault(r["region"], [0, 0.0, 0])
        g[0] += int(r["units"])
        g[1] += float(r["price"])
        g[2] += 1
    assert len(groups) == 4
    return profile


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="/tmp/tv-table-bench.csv")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    path = Path(args.path)
    generate(path, args.n)
    print(f"generated {args.n} rows at {path}")
    for name, fn in [("pandas", lambda: pandas_work(path)), ("stdlib", lambda: stdlib_work(path))]:
        median, samples = timed(fn)
        print(f"BENCH {name} describe+group_by: {median:.1f} ms  samples={[round(s, 1) for s in samples]}")
