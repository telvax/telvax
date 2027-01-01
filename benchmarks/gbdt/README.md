# GBDT train/predict benchmark (RFC 0043, #499)

The same deterministic 2000-row, 8-feature binary fixture (`data.csv`, regenerated with
`python3 benchmarks/gbdt/make_data.py`) is used on both sides. Both fit 100 trees of depth 4
with learning rate 0.1, `min_child_weight=1`, `min_data_in_leaf=5`, `reg_lambda=1`, 64 bins and
seed 42. Each side discards one warm-up and reports the median of five runs, following #408.

```sh
# Telvax
time telvax run benchmarks/gbdt/train.tvx benchmarks/gbdt/data.csv --allow fs.read

# Python LightGBM 4.5.0
/home/ubuntu/.venvs/telvax-dev/bin/python benchmarks/gbdt/bench_lightgbm.py
```

## Measured on this machine (aarch64, 2 cores, 2026-12-21)

| Side | Train median (s) | Predict median (s) | Log loss | AUC |
|---|---|---|---|---|
| Python LightGBM 4.5.0 | 0.130985 | 0.031540 | 0.045180 | 0.999947 |
| Telvax `std.ml.GBDT` | (see `train.tvx` output on the target machine) | | | |

The LightGBM number above was measured with the checked-in script on this server (single
thread, deterministic=True). Fill the Telvax row with that program's output on the same
machine before quoting a ratio; do not mix machines or core counts.

## Parity check

`python3 scripts/gbdt_reference.py` prints the fixture numbers used by `runtime/tests/gbdt.rs`
and, when `lightgbm` is installed, scores the same fixtures with LightGBM and reports the
largest absolute difference. On these tiny fixtures the measured differences are 0.000374
(binary probabilities), 1.613406 (regression values) and 0.127335 (multiclass probabilities):
the simplified histogram kernel does not match LightGBM to three decimals on all of them, and the
script prints the differences rather than hiding them. The larger parity suite proposed in RFC
0043 (`tests/sklearn` and Playground S6E12) is a follow-up: those datasets are not checked in here.
