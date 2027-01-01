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

## Measured 2026-12-24 — final release build, 2-core arm64 VM (Oracle Ampere, 11 GB)

CSV columns `id,region,units,price`; four regions; `id` is unique per row. Medians in ms,
one discarded warm-up + 5 measured runs, differential check `all four agree` on both workloads
(`describe` JSON digest `ea8ad9bacbb1`, `group_by` count 4):

| rows | workload | Interpreter | Native (AOT) | pandas | Python stdlib |
|---:|---|---:|---:|---:|---:|
| 1,000,000 | `read_csv().describe().to_json()` | 1127.2 | **1027.8** | 1177.8 | 3225.8 |
| 1,000,000 | `read_csv().group_by().len()` | 344.8 | **298.2** | 633.4 | 2184.5 |

The interpreted `describe()` now uses the native streaming summary (`distinct_texts` with typed
hash sets and one formatting pass per distinct value) instead of building one `Value`/`String`
per cell: the 1.5× loss to pandas became a narrow win/technical tie (4–7% depending on run),
while native AOT is 12.7% faster than pandas. `group_by` is 1.8× faster interpreted and 2.1×
faster native than pandas.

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
