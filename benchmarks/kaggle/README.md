# Kaggle benchmark

`compare.py` times the same CSV through a typed Telvax table and through Python baselines, with the
median of 5 runs after one discarded warm-up; it also prints the min and max of those runs so the
spread is visible. The standard-library baseline always runs; the pandas
baseline is added automatically when pandas is installed. It needs only `python3` and a release
`telvax` binary, so it can be checked on any machine:

```sh
cargo build --release -p telvax_cli
python3 benchmarks/kaggle/compare.py --rows 100000 --runs 5
python3 benchmarks/kaggle/compare.py --rows 1000000 --runs 5   # large volume
```

`kaggle-benchmark.ipynb` is the same comparison prepared for a Kaggle Notebook: it uses pandas for
the Python side and a pinned Telvax wheel from a Kaggle Dataset. Upload the notebook and the wheel,
enable internet for the install cell only, then run all cells. Report the notebook output with the
machine type in a pull request; a Kaggle CPU is not the same as a laptop and numbers from one are not
evidence for the other.

The methodology (same input, discarded warm-up, median of 5, at least 5% to call it faster) is the one
used by `benchmarks/` and issue #408. This directory does not replace those benchmarks; it makes the
same question answerable on the hardware a Kaggle participant actually has.

## Measured on the development server (Ubuntu 24.04, x86_64, Python 3.12.3, pandas 3.1.2)

| Rows | Python (stdlib) | pandas | Telvax | Telvax vs stdlib | Telvax vs pandas |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 161.6 ms | 19.7 ms | 30.0 ms | 5.39x faster | 0.66x (slower) |
| 1,000,000 | 1554.4 ms | 77.8 ms | 207.8 ms | 7.48x faster | 0.37x (slower) |

The means match on both sides to four decimals. Honest reading: the typed table plus the interpreter
is much faster than a naive Python loop, but it is **not** faster than pandas for a single column
mean. Tables, SQL and most of `std` are still interpreter-only, which is exactly what #486 (native
backend for tables) is for. Do not claim a win over pandas from this benchmark; use it to measure
the gap and close it.
