"""AOT (telvax build) native half of the differential table benchmark.

Builds one executable per workload (not timed), then times the AOT executable, the interpreter,
pandas and the Python stdlib on the same CSV: median of 5 after one discarded warm-up.

Usage: python3 benchmarks/tables/bench_tables_aot.py --telvax target/release/telvax --n 200000
"""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

from bench_tables_release import generate, pandas_describe, pandas_grouped, stdlib_describe, stdlib_grouped, py


def program(csv_path: Path, kind: str) -> str:
    if kind == "describe":
        body = f'''\nfn main() -> i32:
    let t: Table[Row] = read_csv("{csv_path}")
    t.describe().to_json("{csv_path}.aot-profile.json")
    0
'''
    else:
        body = f'''\nfn main() -> i32:
    let t: Table[Row] = read_csv("{csv_path}")
    if t.group_by(["region"], ["units:sum", "price:mean"]).len() == 4:
        0
    else:
        1
'''
    return '''type Row:
    id: Int
    region: Text
    units: Int
    price: Float
''' + body


def timed(cmd, runs=6):
    samples, out = [], ""
    for i in range(runs):
        start = time.perf_counter()
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        ms = (time.perf_counter() - start) * 1000
        if i:
            samples.append(ms)
    return statistics.median(samples), samples, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--telvax", default="target/release/telvax")
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--out", default="/tmp/tv-table-aot-bench")
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "data.csv"
    generate(csv_path, args.n)
    print(f"# n={args.n} csv={csv_path} telvax={args.telvax}")

    for workload in ["describe", "grouped"]:
        src = root / f"{workload}.tvx"
        src.write_text(program(csv_path, workload))
        exe = root / workload
        build = subprocess.run([args.telvax, "build", str(src), "-o", str(exe)],
                               capture_output=True, text=True)
        assert build.returncode == 0, f"build failed: {build.stderr}"
        answers = {}
        for side in ["interpreter", "native-aot", "pandas", "stdlib"]:
            profile = Path(str(csv_path) + ".aot-profile.json") if side == "native-aot" else \
                      (root / f"profile-{workload}-{side}.json")
            if side == "interpreter":
                isrc = root / "bench-interpreter.tvx"
                if workload == "describe":
                    isrc.write_text(program(csv_path, workload).replace(".aot-profile.json", ".run-profile.json"))
                else:
                    isrc.write_text(program(csv_path, workload))
                cmd = [args.telvax, "run", str(isrc), "main"]
                profile = Path(str(csv_path) + ".run-profile.json")
            elif side == "native-aot":
                cmd = [str(exe)]
            elif side == "pandas":
                cmd = py("pandas_" + workload, csv_path, profile)
            else:
                cmd = py("stdlib_" + workload, csv_path, profile)
            median, samples, out = timed(cmd)
            print(f"BENCH {workload} {side}: {median:.1f} ms  "
                  f"samples={[round(s,1) for s in samples]}  stdout={out[:40]!r}")
            if workload == "describe":
                payload = json.loads(profile.read_text())
                answers[side] = (len(payload), hashlib.sha256(
                    json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12])
            else:
                answers[side] = 4 if side in ("interpreter", "native-aot") else int(out)
        base = answers["interpreter"]
        assert all(v == base for v in answers.values()), f"mismatch: {answers}"
        print(f"CHECK {workload}: all four agree ({base})")
