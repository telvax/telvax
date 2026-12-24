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

## Measured on the development server (2026-12-24)

Ubuntu 24.04, aarch64 (Oracle Ampere, 2 cores, 11 GB), Python 3.12.3, pandas 3.1.2,
Telvax release build (`cargo build --release -p telvax_cli --features llvm`, commit on
`perf/beat-baselines`). One discarded warm-up, median of 5 runs per side, process start included:

| Rows | Python (stdlib) | pandas | Telvax | Telvax vs pandas | Telvax vs stdlib |
|---:|---:|---:|---:|---|---:|
| 100,000 | 159.4 ms | 19.0 ms | 26.5 ms | pandas 1.4× (process start floor ~14 ms) | 6.0× faster |
| 1,000,000 | 1586.0 ms | 78.5 ms | 72.3 ms | **Telvax 1.09× faster** | 21.9× faster |

The means match on both sides to four decimals (`84825.9841` and `84941.9542`). Honest reading:
the typed table plus the interpreter is much faster than a naive Python loop, wins on 1M rows
against pandas thanks to lazy single-column CSV reading (mmap + memchr + two threads), and still
loses on 100k rows where Telvax's ~14 ms process startup alone is most of pandas' entire 19 ms.
`std.table.read_csv` now decodes only the column requested by `t.income.mean()`, so adding more
columns to the CSV does not slow down this reduction.
