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

2026-12-14, 2-core arm64 VM (Oracle Ampere, 11 GB), CPython 3.12.3, Telvax release build
(`cargo build --release -p telvax_cli`). Median of 5 after one discarded run; both sides print the
same checksum. Faster means at least 5% lower median, the rule used by the ports.

| n | workload | Python | Telvax | Speedup | Faster |
|---|---|---|---|---|---|
| 5,000 | set | 15.4 ms | 5.4 ms | 2.83x | yes |
| 5,000 | set-bulk | 15.4 ms | 4.7 ms | 3.23x | yes |
| 5,000 | time | 30.3 ms | 10.6 ms | 2.86x | yes |
| 20,000 | set | 22.4 ms | 6.8 ms | 3.32x | yes |
| 20,000 | set-bulk | 21.6 ms | 5.9 ms | 3.65x | yes |
| 20,000 | time | 52.7 ms | 26.2 ms | 2.01x | yes |
| 100,000 | set | 48.7 ms | 11.8 ms | 4.14x | yes |
| 100,000 | set-bulk | 38.9 ms | 7.9 ms | 4.94x | yes |
| 100,000 | time | 171.9 ms | 109.2 ms | 1.57x | yes |

`set-bulk` is the way a data language is used over a large collection: one call per operation, with
the loop in the runtime. Both Set workloads now beat CPython at every size: the scalar loop no longer
pays per-statement dispatch, and the batch API no longer pays a hash probe and a 32-byte `MapKey`
per item. Membership is O(1) on both sides; the gap was the value and interpreter layers.

`std.time` is 1.5–3x faster than `datetime`/`zoneinfo` at every size: the parts are direct `chrono`
calls, the IANA name is parsed once per thread and the conversion per item is a few arithmetic
operations. The Set change does not slow it down.

What was done for `Set`: a hash set with FNV-1a and the key order built only when it is read;
primitive writes in the hasher combined in one multiply instead of eight byte steps; one lock per
batch instead of one per item; no intermediate `Vec<MapKey>`; set algebra that builds one hash table
instead of cloning tables. #491 adds the two lower-cost paths behind these numbers. `SetVal` keeps a
growable bitmap when every key so far is a small non-negative `Int`: insert, lookup, remove, `len`,
ordering and set algebra work on the bitmap, and any other key (or an int outside the bound) moves
the set to the hash table for good, so tuples, structs and enums keep their key rules, sharing and
deterministic order. The interpreter compiles a `while i < n` loop whose body is only Set operations
and counter increments into a plan once and runs it in one call, including in the compiled-closure
path `telvax run` uses; there is no per-statement dispatch in the loop. Coverage, profiling,
debugging, mocks, a step limit and any shape outside that grammar fall back to the ordinary
evaluator. `Interp::set_set_fastpath(false)` turns the fast path off, and the tests compare both
paths.

```sh
cargo build --release -p telvax_cli
python3 benchmarks/features/compare.py --check --n 100000
```

The end-to-end ports in `benchmarks/ports/` remain faster than their Python in every measured
workload, and the vectorised Arrow/DataFusion path in `benchmarks/README.md` (120 M rows/s for a SQL
filter) is the intended fast path for big data.
