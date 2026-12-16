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

## Reproduce

```sh
source ~/.venvs/telvax-dev/bin/activate
python prepare.py
python benchmark.py --telvax /home/ubuntu/repos/telvax-onnxfast/target/release/telvax
```
