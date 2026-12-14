# The new features against Python

Same work on both sides, same checksum printed, one discarded run and the median of 5, as in
`benchmarks/ports/README.md`. Always use a release build of the CLI.

```sh
cargo build --release -p telvax_cli
python3 benchmarks/features/compare.py                 # all three workloads
python3 benchmarks/features/compare.py --check         # fails if Telvax is not >= 5% faster
python3 benchmarks/features/compare.py --n 100000
```

* `set.tvx` / `set.py` — build a `Set[Int]` item by item, look every item up, then the set algebra.
* `set-bulk.tvx` / `set-bulk.py` — the same work with the batch API: `insert_all`, `count_present`,
  `union`, `intersection`, `difference` in one call each, as a data program would use it.
* `time.tvx` / `time.py` — `std.time.add_days` and the parts of a time, plus an IANA zone lookup per item.

The Python side uses CPython's `set` and `datetime`/`zoneinfo`; the Telvax side runs in the interpreter
(the native backend does not compile `Set` or `std.time`). The comparison is therefore whole-program,
including the interpreter, as a user runs it.

## Results

2026-12-09, 2-core arm64 VM (Oracle Ampere, 11 GB), CPython 3.12.3, Telvax release build.
Median of 5 after one discarded run; both sides print the same checksum. Faster means at least 5%
lower median, the rule used by the ports.

| n | workload | Python | Telvax | Speedup | Faster |
|---|---|---|---|---|---|
| 5,000 | set | 15.0 ms | 11.6 ms | 1.29x | yes |
| 5,000 | set-bulk | 15.6 ms | 8.1 ms | 1.93x | yes |
| 5,000 | time | 29.6 ms | 10.4 ms | 2.86x | yes |
| 20,000 | set | 21.2 ms | 30.5 ms | 0.70x | **no** |
| 20,000 | set-bulk | 20.2 ms | 14.8 ms | 1.37x | yes |
| 20,000 | time | 51.8 ms | 26.0 ms | 1.99x | yes |
| 100,000 | set | 47.6 ms | 137.9 ms | 0.34x | **no** |
| 100,000 | set-bulk | 40.2 ms | 58.3 ms | 0.69x | **no** |
| 100,000 | time | 171.2 ms | 115.0 ms | 1.49x | yes |

`set-bulk` is the way a data language is used over a large collection: one call per operation, with
the loop in the runtime. It is faster up to 20,000 items; at 100,000 CPython's `set` is still 1.7x
faster. The scalar loop keeps losing from 20,000 on: membership is O(1) on both sides, but the
interpreter pays per statement and per call where CPython pays once per loop.

`std.time` is 1.5–3x faster than `datetime`/`zoneinfo` at every size: the parts are direct `chrono`
calls, the IANA name is parsed once per thread and the conversion per item is a few arithmetic
operations.

What was done for `Set` along the way: a hash set with FNV-1a and the key order built only when it is
read; primitive writes in the hasher combined in one multiply instead of eight byte steps; one lock
per batch instead of one per item; no intermediate `Vec<MapKey>`; set algebra that builds one hash
table instead of cloning tables. It took the bulk case from 103 ms to 58.3 ms at 100,000 items.

The numbers above are the pre-#491 baseline. #491 adds two lower-cost paths, both measured by the
same `compare.py`: `SetVal` keeps a growable bitmap when every key is a small non-negative `Int`
(insert, lookup, remove, `len`, ordering and set algebra work on the bitmap, and any other key moves
the set to the hash table for good), and the interpreter runs a `while i < n` membership loop whose
body is only `Set` operations and counter increments in one call instead of dispatching every
statement. Coverage, profiling, debugging, mocks, a step limit and any shape outside that grammar
fall back to the ordinary evaluator.

Final post-#491 numbers are still to be measured: the shared 2-core VM was saturated by concurrent
builds (load average above 20, swap exhausted), and both the release LTO link and the measurement
run stalled. On an unloaded machine the check is:

```sh
cargo build --release -p telvax_cli
python3 benchmarks/features/compare.py --check --n 100000
```

The end-to-end ports in `benchmarks/ports/` remain faster than their Python in every measured
workload, and the vectorised Arrow/DataFusion path in `benchmarks/README.md` (120 M rows/s for a SQL
filter) is the intended fast path for big data.
