# The new features against Python

Same work on both sides, same checksum printed, one discarded run and the median of 5, as in
`benchmarks/ports/README.md`. Always use a release build of the CLI.

```sh
cargo build --release -p telvax_cli
python3 benchmarks/features/compare.py                 # both workloads
python3 benchmarks/features/compare.py --check         # fails if Telvax is not >= 5% faster
python3 benchmarks/features/compare.py --n 100000
```

* `set.tvx` / `set.py` — build a `Set[Int]`, look every item up, union, intersection and difference.
* `time.tvx` / `time.py` — `std.time.add_days` and the parts of a time, plus an IANA zone lookup per item.

The Python side uses CPython's `set` and `datetime`/`zoneinfo`; the Telvax side runs in the interpreter
(the native backend does not compile `Set` or `std.time`). The comparison is therefore whole-program,
including the interpreter, as a user runs it.

## Results

Fill after running `compare.py` on the target machine; include the machine, the Telvax commit and the
Python version. Faster means at least 5% lower median, the rule used by the ports.
