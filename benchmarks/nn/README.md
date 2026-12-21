# `std.nn` training benchmark

`train.tvx` runs 1,000 Adam steps of a two-parameter logistic regression on four rows. It is
small on purpose: the point is the overhead of the training loop in Telvax, not the arithmetic.

```sh
time telvax run benchmarks/nn/train.tvx
```

The tape and the optimizers are native values and, like the other `std.ml` handles, run in the
interpreter; `telvax build` reports them as unsupported constructs. Forward inference on the
saved tensors does lower to MLIR, so serving stays native. A native training loop is a follow-up
to #490.

The numbers checked by `runtime/tests/nn.rs` are reproducible with `python3 scripts/nn_reference.py`.

## Native head fit (`std.ml.fit_logistic`, #582)

`fit_logistic.tvx` times the small hyperparameter grid of the fruit pipeline (3 values of C x 3
iteration counts = 9 fits) on a deterministic 500x16, three-class sparse head. It runs the same
grid twice: once through the native `std.ml.fit_logistic` kernel, once through the interpreted
L-BFGS loop of `learn.optimize` (both use the native objective and direction kernels). The two
theta vectors agree bit for bit; `runtime/tests/fit_logistic.rs` checks that and the argument
errors.

```sh
time telvax run benchmarks/nn/fit_logistic.tvx
```

The program prints a one-run and a five-run average per path. Measured on this server
(aarch64, 2 cores, 500x16, three classes, nine fits):

| Path | 1 run (s) | 5 runs, average (s) |
|---|---|---|
| Native `std.ml.fit_logistic` | 0.745286 | 0.343834 |
| Interpreted `learn.optimize` loop | 1.428604 | 1.292958 |

The two paths produce bit-identical theta. It is a small, self-contained head benchmark; the
end-to-end 5000/200/100 fruit split is in `benchmarks/fruit-classification/BENCHMARK.md`.
