# Benchmark: Python baseline vs Telvax (fruit classification)

The same deterministic dataset and the same frozen ONNX backbone are used by both programs.
One run of each side is discarded as a warm-up; the numbers below are the median of 5 end-to-end wall-clock runs, as measured by `benchmark.py`. The stage columns are the medians of the timers each program records itself, so they add up to less than the total (process startup and model loading are outside the stages).

- Date (UTC): 2026-12-16 04:23:14
- OS: Linux-7.0.0-1013-oracle-aarch64-with-glibc2.39
- Kernel: 7.0.0-1013-oracle
- CPU: Neoverse-N1 (aarch64); 2 logical cores
- Python: 3.12.3 (/home/ubuntu/.venvs/telvax-dev/bin/python)
-   numpy: 2.5.5
-   PIL: 13.0.0
-   onnxruntime: 1.32.0
-   sklearn: 1.10.0
- Telvax: telvax 1.0.0 (/home/ubuntu/repos/telvax-onnxfast/target/release/telvax)
- Backbone exported with torch 2.15.0+cpu, ONNX opset 13
- Dataset: 50 train + 25 test PNGs, 5 classes, 200x200 source resized to 160x160
- Backbone: frozen CNN stand-in for MobileNetV2, input `input:float32[batch,160,160,3]` (NHWC, as `std.image` produces), output `features:float32[batch,32]` (global average pooling); one ONNX Runtime call per split
- Head: logistic regression / softmax, C=1.0, L-BFGS, at most 200 iterations

## Results

| Implementation | Total (s) | Image loading (s) | ONNX inference (s) | Head training (s) | Metrics (s) |
|---|---|---|---|---|---|
| Python | 1.8382 | 0.1158 | 0.4374 | 0.0240 | 0.0118 |
| Telvax | 0.6737 | 0.1089 | 0.4526 | 0.0223 | 0.0001 |

Python / Telvax total-time ratio: **2.73x** (a ratio above 1 means Telvax is faster).

## Before (pre-optimization)

Measured on the same machine and data **before** the zero-copy tensor handoff and batch inference: the backbone then had a fixed `[1,160,160,3]` input and each side called ONNX Runtime once per image (commit 27a635f7, 2026-12-15 23:05:48 UTC). The numbers below are the earlier measurements, not estimates; the table above is the current run.

| Implementation | Total (s) | Image loading (s) | ONNX inference (s) | Head training (s) | Metrics (s) |
|---|---|---|---|---|---|
| Python | 1.8075 | 0.1185 | 0.3582 | 0.0244 | 0.0120 |
| Telvax | 0.7730 | 0.1903 | 0.4565 | 0.0218 | 0.0001 |

Python / Telvax total-time ratio then: **2.34x**.

## Correctness on the same data

- Match: **yes**. 25/25 predictions and all four metrics identical.

## Batch size: one call vs chunks (#581)

The 50/25 generated split above is too small to show the batch-size trade-off. Reported on the full Kaggle fruit
classification dataset (5000 train / 200 valid / 100 test images, frozen CNN backbone, script-mode pipeline) with the
Telvax `large` build:

| Inference strategy | Telvax large |
|---|---|
| one `run` per image | 9.109 s |
| one `run_batch` of 5000 | 18.408 s |
| `run_batch` in chunks of 64 | 5.717 s |

One call over 5000 images was **2x slower** than per-image `run`: stacking 5000 tensors and splitting the flat output
dominated the saved dispatch. Chunking fixes the stack, and `OnnxValue.rows(width)` removes the interpreter's
`floats()` + `slice` loop as well. Machines and models differ, so 32-128 rows per call is a starting range, not a fixed
value: `run_batch(t)` now picks a chunk from the tensor shape (about 16 MB of f32 input per call, clamped to 32-128),
`run_batch(t, 64)` sets it explicitly, and `run_batch(t, 0)` keeps the old one-call behaviour.

To measure it on the generated dataset on your machine (one discarded warm-up and the median of 5 runs per size, with
a check that every size returns the same rows):

```sh
cd benchmarks/fruit-classification
python prepare.py
telvax run bench_batch.tvx main
```

## Reproduce

```sh
source ~/.venvs/telvax-dev/bin/activate
python prepare.py
python benchmark.py --telvax /home/ubuntu/repos/telvax-onnxfast/target/release/telvax
```

## Native image kernels: old (interpreter) vs new (`telvax build`)

`std.image.resize` and `std.image.normalize` now lower to native MLIR kernels. The full
`classify.tvx` program cannot be built with `telvax build` (ONNX, tables, `Result`, `?` and the
symbolic shape of a decoded image are interpreter-only), so this measures the two kernels directly
on real fruit pixels instead of inventing a number for the end-to-end pipeline. `benchmark_native.py`
generates a program whose source tensor is a 32x32 thumbnail of `data/test/apple_00.png` (the
output of both kernels is still 160x160x3, as in the pipeline), runs `resize(160, 160)` followed by
`normalize(ImageNet mean/std)` 75 times — once per image of the benchmark dataset — and times one
discarded warm-up plus the median of 5 runs. Both sides compile/parse once and execute the same
program; only the execution backend differs. Measured on this machine at 2026-12-16 03:53:08 UTC,
Linux aarch64, 2 cores, with `telvax` built with `--features llvm`.

| Path | Median of 5 (s) | 5 runs (s) |
|---|---|---|
| Old — interpreter (`telvax run`) | 1.5269 | 1.4559, 1.7237, 1.5111, 1.5269, 1.8670 |
| New — native AOT (`telvax build`) | 0.0796 | 0.0796, 0.0800, 0.0795, 0.0795, 0.0862 |

Interpreter / native median ratio: **19.18x**. This is the preprocessing-kernel stage only; it
does not include JPEG/PNG decoding (`std.image.load`/`decode` are still interpreted) or the
`std.tensor.to_vec`/ONNX hand-off, and it is **not** a claim about the 0.1903 s end-to-end image
stage in the table above. The two paths were checked to produce the same f32 output in
`compiler/ir/tests/image.rs` on PNG and JPEG pixels.

Reproduce:

```sh
cd benchmarks/fruit-classification
source ~/.venvs/telvax-dev/bin/activate
python prepare.py
python benchmark_native.py --telvax /path/to/telvax-with-llvm
```
