# Native tables: differential benchmark (RFC 0028)

Rule of telvax/telvax#408: same input, same machine, process start included, median of 5 after one
discarded warm-up; a tie within 5% is not a win. All four sides produce the same profile (same JSON
digest) or the same group count. Harnesses:

* `bench_tables_aot.py` — native side is `telvax build` followed by running the produced executable.
* `bench_tables_release.py` — native side is `telvax jit` (MLIR JIT).

```sh
cargo build --release -p telvax_cli --features llvm
cargo build --release -p telvax_runtime --lib   # staticlib linked into AOT executables
source ~/.venvs/telvax-dev/bin/activate
python3 benchmarks/tables/bench_tables_aot.py --telvax target/release/telvax --n 200000
python3 benchmarks/tables/bench_tables_aot.py --telvax target/release/telvax --n 1000000
```

## Measured 2026-12-15 — final release build, 2-core arm64 VM (Oracle Ampere, 11 GB)

CSV columns `id,region,units,price`; four regions; `id` is unique per row. Medians in ms.

| rows | workload | Interpreter | Native (AOT) | pandas | Python stdlib |
|---:|---|---:|---:|---:|---:|
| 200,000 | `read_csv().describe().to_json()` | 369.4 | **180.8** | 597.3 | 639.7 |
| 200,000 | `read_csv().group_by().len()` | 76.2 | **61.7** | 499.7 | 460.5 |
| 1,000,000 | `read_csv().describe().to_json()` | 1747.3 | **968.0** | 1137.5 | 3150.9 |
| 1,000,000 | `read_csv().group_by().len()` | 294.3 | **265.4** | 606.6 | 2137.9 |

Phase 1 tied pandas at 1M rows (1094 vs 1125 ms, within the 5% tie rule). Phase 2 streams the
profile JSON straight to a buffered file instead of building a `serde_json::Value` tree of every
distinct value: 1M `describe()` is now **968 ms, 15% faster than pandas** on the same CSV and
machine, and 1.8x faster than the interpreter. The output is byte-identical to the interpreter's
(checked in the differential test and by JSON digest in the harness). `group_by` is 2.3x faster
than pandas and 11% faster than the interpreter.

The JIT harness remains in the repository; JIT compilation adds a fixed ~40 ms per process, so the
AOT executable is the path the RFC's performance bar is measured on.

## What was optimised

* `describe()` no longer builds one `Value` and one sorted `String` per cell: the ABI deduplicates
  typed Arrow values with hash sets, formats only the first row of each distinct value through the
  interpreter's own `cell`/`show`, and writes the pretty JSON directly with serde's string escaping.
* The ABI keeps one interpreter per schema+caps in a thread local instead of rebuilding it per call.
* Native `group_by` uses a typed `HashMap` over text keys instead of `RowConverter` byte rows;
  aggregation rules are copied from the interpreter and the output passes through `conform`.
* `filter` and `with_column` closures are serialised into a small grammar at compile time and
  evaluated over Arrow cells with the interpreter's own value operations; unsupported closure
  bodies are diagnosed with their source span.
* Native table I/O enforces `fs.read` / `fs.write` capabilities (`TELVAX_NATIVE_CAPS`, set from
  `telvax jit --allow` / `telvax build --allow`, read by AOT executables at run time), producing the
  interpreter's exact error message.

No number in this file was adjusted to turn a loss into a win.
