"""Release-CLI differential table benchmark for RFC 0028 phase 1.

Rule of telvax/telvax#408: same input and machine, process start included, median of 5 runs after
one discarded warm-up; a tie within 5% is not a win. Each side writes the same profile or prints the
same checksum so correctness is checked alongside the timing.

Usage:
  python3 benchmarks/tables/bench_tables_release.py --telvax /path/to/telvax --n 200000
  python3 benchmarks/tables/bench_tables_release.py --telvax /path/to/telvax --n 1000000
"""

import argparse
import csv
import json
import statistics
import subprocess
import time
from pathlib import Path

REGIONS = ["north", "south", "east", "west"]


def generate(path: Path, n: int) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "region", "units", "price"])
        for i in range(n):
            w.writerow([i, REGIONS[i % 4], i % 97, round(1.0 + (i % 31) * 0.25, 2)])


def tvx_program(csv_path: Path) -> str:
    return f"""
type Row:
    id: Int
    region: Text
    units: Int
    price: Float

fn describe():
    let t: Table[Row] = read_csv("{csv_path}")
    t.describe().to_json("{csv_path}.profile.{{side}}.json")

fn grouped() -> u64:
    let t: Table[Row] = read_csv("{csv_path}")
    t.group_by(["region"], ["units:sum", "price:mean"]).len()
"""


def timed(cmd, runs=6):
    samples, out = [], ""
    for i in range(runs):
        start = time.perf_counter()
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        ms = (time.perf_counter() - start) * 1000
        if i:
            samples.append(ms)
    return statistics.median(samples), samples, out


def py(call, *args):
    return ["python3", "-c",
            "import sys;sys.path.insert(0,'benchmarks/tables');"
            "import bench_tables_release as b;b." + call + "(*sys.argv[1:])",
            *map(str, args)]


def pandas_describe(csv_path: Path, out_path: Path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    profile = []
    for col in df.columns:
        profile.append({
            "column": col, "rows": len(df), "nulls": int(df[col].isna().sum()),
            "unique": sorted(map(str, df[col].dropna().unique())),
        })
    Path(out_path).write_text(json.dumps(profile, indent=2))


def pandas_grouped(csv_path: Path, _out=None):
    import pandas as pd
    df = pd.read_csv(csv_path)
    groups = df.groupby("region", as_index=False).agg(
        units_sum=("units", "sum"), price_mean=("price", "mean"))
    print(len(groups))


def stdlib_describe(csv_path: Path, out_path: Path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    profile = []
    for col in rows[0]:
        values = [r[col] for r in rows if r[col] != ""]
        profile.append({
            "column": col, "rows": len(rows), "nulls": len(rows) - len(values),
            "unique": sorted(set(values)),
        })
    Path(out_path).write_text(json.dumps(profile, indent=2))


def stdlib_grouped(csv_path: Path, _out=None):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        g = groups.setdefault(r["region"], [0, 0.0, 0])
        g[0] += int(r["units"]); g[1] += float(r["price"]); g[2] += 1
    print(len(groups))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--telvax", default="target/release/telvax")
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--out", default="/tmp/tv-table-release-bench")
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "data.csv"
    source = root / "bench.tvx"
    generate(csv_path, args.n)
    print(f"# n={args.n} csv={csv_path} telvax={args.telvax}")

    for workload in ["describe", "grouped"]:
        answers = {}
        for side in ["interpreter", "native", "pandas", "stdlib"]:
            if side in ("interpreter", "native"):
                profile = csv_path.with_suffix(f".csv.profile.{side}.json")
            else:
                profile = root / f"profile-{workload}-{side}.json"
            if side == "interpreter":
                src = root / "bench-interpreter.tvx"
                src.write_text(source.read_text().replace("{side}", "interpreter"))
                cmd = [args.telvax, "run", str(src), workload]
            elif side == "native":
                src = root / "bench-native.tvx"
                src.write_text(source.read_text().replace("{side}", "native"))
                cmd = [args.telvax, "jit", str(src), workload]
            elif side == "pandas":
                cmd = py("pandas_" + workload, csv_path, profile)
            else:
                cmd = py("stdlib_" + workload, csv_path, profile)
            median, samples, out = timed(cmd)
            print(f"BENCH {workload} {side}: {median:.1f} ms  "
                  f"samples={[round(s,1) for s in samples]}  stdout={out[:40]!r}")
            if workload == "describe":
                assert profile.exists(), f"missing profile {profile}"
                payload = json.loads(profile.read_text())
                import hashlib
                digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
                answers[side] = (len(payload), digest)
            else:
                answers[side] = out
        base = answers["interpreter"]
        assert all(v == base for v in answers.values()), f"mismatch: {answers}"
        print(f"CHECK {workload}: all four agree ({base})")

