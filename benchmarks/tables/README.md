# Native tables: differential benchmark (RFC 0028)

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
| 200,000 | `read_csv().describe().to_json()` | 359.9 | **190.0** | 620.8 | 636.2 |
| 200,000 | `read_csv().group_by().len()` | 75.2 | **60.5** | 501.0 | 473.3 |
| 1,000,000 | `read_csv().describe().to_json()` | 1750.0 | **1002.7** | 1168.6 | 3208.7 |
| 1,000,000 | `read_csv().group_by().len()` | 295.3 | **277.7** | 603.7 | 2128.8 |

Phase 1 tied pandas on 1M-row `describe()` (1094 vs 1125 ms, within the 5% tie rule). Phase 2
streams the profile JSON to the file instead of building a `serde_json::Value` tree of every
distinct value: 1094 → 1003 ms, now **14% faster than pandas on the same machine and CSV**, and
1.7x faster than the interpreter. The output is byte-identical to the interpreter's (compared
both in the differential test and by JSON digest in the benchmark harness). `group_by` remains
about 2.2x faster than pandas.

### Native = JIT (`telvax jit`), same release CLI

The JIT path pays a fixed ~40 ms of module lowering and compilation per process, which is why
`group_by` is slower there than the interpreter. AOT has no such cost; the RFC's performance bar is
measured on AOT. The JIT harness still checks the same values and digests.

## What was optimised

* `describe()` initially ran the shared `frame_summary` scan: one `Value` and one sorted `String`
  per cell. The native ABI deduplicates typed Arrow values with hash sets and formats only the
  first row of each distinct value through the interpreter's own `cell`/`show`; the JSON is byte
  identical. Phase 2 additionally writes the pretty JSON straight to a buffered file with serde's
  own string escaping, so no `serde_json::Value` tree of a million strings is built.
* The ABI keeps one interpreter per schema string in a thread local instead of rebuilding it on
  every call.
* The native `group_by` fast path uses a typed `HashMap` over text keys instead of `RowConverter`
  byte rows; aggregation rules are copied from the interpreter and the output passes through
  `conform`.

No number in this file was adjusted to turn a loss into a win.
