# Native tables: differential benchmark (RFC 0028 phase 1)

Rule of telvax/telvax#408: same input, same machine, process start included, median of 5 after one
discarded warm-up; a tie within 5% is not a win. All four sides produce the same profile (same JSON
digest) or the same group count. There are two harnesses:

* `bench_tables_release.py` — native side is `telvax jit` (MLIR JIT).
* `bench_tables_aot.py` — native side is `telvax build` followed by running the produced executable.

```sh
cargo build --release -p telvax_cli --features llvm
cargo build --release -p telvax_runtime --lib   # staticlib linked into AOT executables
source ~/.venvs/telvax-dev/bin/activate
python3 benchmarks/tables/bench_tables_aot.py --telvax target/release/telvax --n 200000
python3 benchmarks/tables/bench_tables_aot.py --telvax target/release/telvax --n 1000000
python3 benchmarks/tables/bench_tables_release.py --telvax target/release/telvax --n 200000
python3 benchmarks/tables/bench_tables_release.py --telvax target/release/telvax --n 1000000
```

## Measured 2026-12-15 — release build, 2-core arm64 VM (Oracle Ampere, 11 GB)

CSV columns `id,region,units,price`; four regions; `id` is unique per row. Medians in ms.

### Native = AOT executable (`telvax build`)

| rows | workload | Interpreter | Native (AOT) | pandas | Python stdlib |
|---:|---|---:|---:|---:|---:|
| 200,000 | `read_csv().describe().to_json()` | 360.5 | **207.3** | 610.4 | 669.0 |
| 200,000 | `read_csv().group_by().len()` | 75.3 | **61.6** | 518.3 | 477.6 |
| 1,000,000 | `read_csv().describe().to_json()` | 1779.3 | **1094.2** | 1125.4 | 3274.0 |
| 1,000,000 | `read_csv().group_by().len()` | 295.0 | **267.9** | 588.8 | 2166.3 |

AOT native is faster than the interpreter on every workload (1.1–1.7x) and at least as fast as
pandas: at 1M rows `describe()` is 2.8% faster, which is a tie under the 5% rule of #408 — it
*matches* pandas rather than beating it. `group_by` is about 2.2x faster than pandas.

### Native = JIT (`telvax jit`), same release CLI

| rows | workload | Interpreter | Native (JIT) | pandas | Python stdlib |
|---:|---|---:|---:|---:|---:|
| 200,000 | `describe()` | 358.9 | 276.1 | 616.6 | 630.5 |
| 200,000 | `group_by()` | 72.7 | 111.3 | 512.6 | 471.8 |
| 1,000,000 | `describe()` | 1735.6 | 1243.0 | 1153.2 | 3198.6 |
| 1,000,000 | `group_by()` | 294.2 | 336.0 | 601.6 | 2181.0 |

The JIT path pays a fixed ~40 ms of module lowering and compilation per process, which is why
`group_by` is slower there than the interpreter at both sizes. That cost is absent from the AOT
executable; AOT is the path the RFC's performance bar is measured on.

## What was optimised (and what the profile showed)

* `describe()` initially ran the shared `frame_summary` scan: one `Value` and one sorted `String`
  per cell. The native ABI now deduplicates typed Arrow values with hash sets and formats only the
  first row of each distinct value through the interpreter's own `cell`/`show`; the JSON is byte
  identical. This removed most of the 1M-row gap (JIT `describe`: 1877 → 1243 ms).
* The ABI was rebuilding an `Interp` and re-parsing the schema string on every call. It now keeps
  one interpreter per schema string in a thread local.
* The native `group_by` fast path uses a typed `HashMap` over text keys instead of `RowConverter`
  byte rows; aggregation rules are copied from the interpreter and the output passes through
  `conform`.
* The remaining bottleneck on the JIT path is compilation, not table execution. The remaining gap
  to beating pandas on 1M-row `describe()` is the pretty-JSON serialisation of a high-cardinality
  column (one million distinct `id` strings); it is the same work pandas does, and is close to
  parity. A concrete next step is to stream the profile JSON with a preallocated buffer instead of
  building a `serde_json::Value` tree of every unique value.

No number in this file was adjusted to turn a loss into a win.
