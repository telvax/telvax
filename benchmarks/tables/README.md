# Native tables: differential benchmark (phase 1)

The rule of #408 applies: same input, same machine, median of 5 after one discarded run, and a tie
within 5% is not a win. Each side prints the same checksum; the two programs do the same work.

* `bench_tables.py` generates the CSV and times pandas and the Python stdlib on `describe()` plus
  `group_by(sum, mean)`. It also copies the CSV to a fixed path for the Telvax side.
* `compiler/ir/tests/native_tables.rs::bench_report` times the interpreter and the JIT on the same
  CSV with `TV_TABLE_CSV` set. It is ignored by default so it never runs in CI.

```sh
source ~/.venvs/telvax-dev/bin/activate
python3 benchmarks/tables/bench_tables.py --n 200000
cd ../../  # the repository root
source ~/.cargo/env && . scripts/llvm-env.sh
TV_TABLE_CSV=/tmp/tv-table-bench.csv cargo test -p telvax_mlir --features llvm \
  --test native_tables bench_report -- --ignored --nocapture
```

## Measured 2026-12-15, 2-core arm64 VM (Oracle Ampere, 11 GB)

200,000 rows, four regions, `id,region,units,price`. Median of 5 after one discarded run.

| Workload | Interpreter | Native (JIT) | pandas | Python stdlib |
|---|---:|---:|---:|---:|
| `read_csv().describe().to_json()` | 2426 ms | 2649 ms | 69 ms | 621 ms |
| `read_csv().group_by().len()` | 1181 ms | 1264 ms | (included above) | (included above) |

**The phase-1 performance bar is NOT met.** The native path reuses the interpreter's Arrow kernels,
so it matches the interpreter's algorithm but not its speed advantage over pandas: the shared
`read_csv` dominates in these measurements, and the JIT adds about 80–220 ms of compilation per
call. Both Telvax numbers are from a **debug** build of the workspace (the development server had
1.8 GB of free disk after building LLVM/MLIR, which is not enough to link the release CLI and the
benchmark binaries). Per #408 the comparison should use a release build; a release run is required
before claiming parity with pandas. Recorded here rather than adjusted: no number has been edited
to make the result look like a win.

What the native path *does* prove: `describe()` now uses Arrow's row encoder and formats only
distinct cells, and the whole table pipeline lowers to a single C ABI call. Once ingestion is
optimised and the benchmark is re-run in release, the remaining gap can be attributed precisely.
