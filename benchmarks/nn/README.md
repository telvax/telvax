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
