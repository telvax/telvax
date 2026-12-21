[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/telvax/telvax/blob/main/benchmarks/fruit-classification/colab.ipynb)

# Fruit classification: from the Kaggle notebook to Telvax

## Kaggle notebook (Telvax only)

[`kaggle.ipynb`](kaggle.ipynb) is the Kaggle version of the original TensorFlow notebook. Every code cell is a shell command: it installs the normal `telvax` binary plus `tvpm install onnx-runtime` and runs [`kaggle_fruit.tvx`](kaggle_fruit.tvx) in script mode. The program builds its `file,label` frames straight from `<split>/<class>/*.jpg` with `std.frame.from_image_dir` (labels from folder names, 1000 images per class in train), so there is no `find`/`awk` CSV step and no fallback for a flat layout. It writes `telvax_result.json` with the same accuracy/precision/recall/F1 and classification report as the Python notebook, plus a Baseline vs Best table.

The frozen MobileNetV2 backbone is transfer learning (`trainable=False`); training or fine-tuning the CNN itself is not available yet because `std.nn` is RFC-gated. The small frozen CNN asset from the release keeps the notebook fast; an optional cell shows how to export the real MobileNetV2 to ONNX once.

The notebook freezes MobileNetV2 (`MobileNetV2(weights="imagenet", include_top=False,
trainable=False)`), runs every image through it, trains a Dense/softmax head on the pooled
features, reports accuracy/precision/recall/F1/`classification_report`, and serves
predictions. This example does the same pipeline in Telvax and measures both sides on the
same generated images (`BENCHMARK.md`).

```sh
cd benchmarks/fruit-classification
source ~/.venvs/telvax-dev/bin/activate       # numpy, pillow, torch, onnx, onnxruntime, scikit-learn
python prepare.py                            # deterministic images, CSVs and backbone.onnx
tvpm install                                 # installs the `learn` package (see telvax.toml)
telvax run classify.tvx main                 # trains the head, evaluates, writes telvax_result.json
python baseline.py                           # the Python equivalent, writes baseline_result.json
python benchmark.py --telvax /path/to/telvax # medians and BENCHMARK.md
```

On macOS with Homebrew, check `python3 --version` before creating that venv. Python 3.15 has no
`onnxruntime` wheel yet, so `pip install onnxruntime` reports "from versions: none". Create the
venv with 3.12 instead (adjust the install line above to use it):

```sh
python3.12 -m venv .venv
source .venv/bin/activate
# then install numpy, pillow, torch, onnx, onnxruntime and scikit-learn
```

`benchmark.py` warns when the Python it was told to use is 3.15 or newer.

`telvax` must be the **ONNX build** (`std.onnx` is an error in the default/lite builds):

```sh
cargo build --release -p telvax_cli --features telvax_cli/onnx
# binary: target/release/telvax (release assets are named telvax-onnx-*)
```

The benchmark uses that release binary for timing; `tvpm add learn` is already recorded in
this folder's `telvax.toml`.

## What the files are

| File | Role |
|---|---|
| `prepare.py` | Generates 5 classes of deterministic coloured shapes (50 train, 25 test PNGs), `train.csv`/`test.csv` with `file,label`, and exports the frozen backbone to `backbone.onnx`. |
| `classify.tvx` | The full program: `std.image.load(...).resize(160,160)` + `std.image.normalize` with ImageNet mean/std, `std.onnx.from_tensor` for a zero-copy handoff, `std.tensor.stack` + `OnnxModel.run_batch` to classify a whole split in chunks (32-128 rows per call by default), `learn.linear.fit_logistic`/`predict_logistic` for the head, `std.ml` metrics, and `POST /predict`. |
| `bench_batch.tvx` | Times `run_batch` with chunk sizes 1, 32, 64, 128 and 0 (one call) on the same stacked batch, checking that every size returns the same rows; reproduces the batch-size recommendation in `BENCHMARK.md`. |
| `baseline.py` | The Python equivalent: Pillow, one batched ONNX Runtime `run`, `sklearn.LogisticRegression` and the same metrics, timed end to end. |
| `benchmark.py` | One discarded warm-up, then 5 runs of each side; writes the measured `BENCHMARK.md` (with a labelled "Before" table from before the batch/zero-copy work) and checks predictions/metrics. |
| `classify.tvx` | The full program: `std.image.load(...).resize(160,160)` + `std.image.normalize` with ImageNet mean/std, `std.onnx.load`/`run` for pooled features, `learn.linear.fit_logistic`/`predict_logistic` for the head, `std.ml` metrics, and `POST /predict`. |
| `classify_light.tvx` | The same program in the light syntax of RFC 0032: short std module names and inferred parameter/result types. Running `main` writes an identical `telvax_result.json`. |
| `classify_script.tvx` | The same pipeline in the script syntax of RFC 0034: no `let`, `var`, `?`, return-type annotations or `type` blocks; bare assignments, implicit error propagation, dynamic `frame.read_csv`, a dynamic endpoint payload and `model.save`. Its predictions and metrics match `classify_light.tvx` (the pasted script form omits the timing-only `stages_s` field). |
| `baseline.py` | The Python equivalent: Pillow, ONNX Runtime, `sklearn.LogisticRegression` and the same metrics, timed end to end. |
| `benchmark.py` | One discarded warm-up, then 5 runs of each side; writes the measured `BENCHMARK.md` and checks predictions/metrics. |
| `head.tvmodel` | Written by `main` with `std.model.save`; loaded once by `serve` in `on_start`. |

## Exporting the frozen backbone from your notebook

Do the export once in Python; no Python runs afterwards.

```python
import torch
from tensorflow.keras.applications import MobileNetV2

# 1. The notebook's frozen backbone, exactly as trained/used there.
backbone = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(160, 160, 3), pooling="avg")
backbone.trainable = False
backbone.save("mobilenetv2_frozen.keras")

# 2. Write a SavedModel of the frozen forward pass (Keras 3 / TensorFlow 2):
import tensorflow as tf
tf.saved_model.save(backbone, "mobilenetv2_savedmodel")

# 3. Convert it to ONNX, e.g.
#    python -m tf2onnx.convert --saved-model mobilenetv2_savedmodel \
#        --input input --output features --output backbone.onnx --opset 13
#    (or export the equivalent torchvision MobileNetV2 with torch.onnx.export).
#    The graph must take NHWC float32 [batch,160,160,3] (a dynamic first dimension)
#    and output one pooled vector per image, float32 [batch,1280]. Exporting a fixed
#    [1,160,160,3] input is fine for single images, but then batch inference cannot
#    run several of them in one call. Name the input "input" and the output "features",
#    or change the two names in classify.tvx to match your graph.
```

`std.image` produces `Tensor[f32, H, W, 3]` in RGB order, pixels in `0..=1`. `preprocess` keeps
that tensor: `std.onnx.from_tensor(x, [1, 160, 160, 3])` hands its f32 buffer to ONNX Runtime
without copying the pixels — **NHWC**, batch of one — for the `/predict` endpoint. Evaluation
preprocesses every image first, joins the tensors with `std.tensor.stack` into one
`[N, 160, 160, 3]` tensor and classifies all N images with `model.run_batch`, which sends 32-128
rows per ONNX Runtime call by default (pass a `chunk` hint to change it, or `0` for one call over
the whole batch); the output rows keep input order. One call over a few thousand images is often
slower than chunking, because stacking and splitting the output dominate the saved dispatch. See
the measured table in `BENCHMARK.md` and run `bench_batch.tvx` on your own machine. The Python
baseline does the same with one `session.run` over a NumPy stack. If you export an NCHW model instead, transpose the pixels in
`preprocess()` (or bake the transpose into the ONNX graph, as `prepare.py` does) and document
it in your copy of this example.

`prepare.py` exports a **small randomly initialised CNN with global average pooling** as a
stand-in for MobileNetV2: same contract (frozen, NHWC input, pooled feature output), but
32 features instead of 1280 so the benchmark finishes in seconds on a shared machine.
It is not an ImageNet-pretrained MobileNetV2 and does not claim its accuracy. Replace
`backbone.onnx` with your exported MobileNetV2 to reproduce the notebook's features.

## Serving

```sh
telvax serve classify.tvx --port 8080
curl -XPOST localhost:8080/predict -H 'content-type: application/json' \
     -d '{"path":"data/test/apple_00.png"}'
# {"path":"data/test/apple_00.png","label":"apple"}
```

`on_start` loads the frozen ONNX model and the saved head once. Requests run the same
preprocessing and `predict_logistic` as the evaluation pass; there is no separate serving
code path to drift.

## What is not reproducible in Telvax today

* **Fine-tuning / training the backbone.** The notebook's plottable fine-tuning history
  needs layers, autodiff, optimizers and a trained-model format for tensors. That is the
  tracking issue **#490** (`std.nn`: autodiff, layers, optimizers, saving a trained
  model; needs an RFC for the tensor/autodiff design). Telvax can *run* a frozen exported
  backbone (`std.onnx`) and fit the head (`learn.linear`), but cannot train the conv
  weights here. The head is saved with `std.model.save`; that covers a plain-value model,
  not a trained tensor graph.
* **Keras Tuner search.** Hyperparameter search over the Dense/softmax head is notebook
  orchestration (it repeatedly builds, trains and discards Keras models). The pieces
  (`std.ml` metrics, `learn.linear.fit_logistic`) are available, but there is no Tuner
  equivalent: the C/iterations in this example are fixed, chosen to match the Python
  baseline rather than searched.
* **Plotly / Matplotlib fine-tuning curves.** Telvax has no plotting library and no
  notebook-style rich display; it reports text metrics and JSON. Keep the plotting in
  Python using the JSON this program writes, or port the curves to a front end outside
  Telvax.
* **Keras layers, callbacks, `model.fit`/`evaluate` and `.h5`/`.keras` files** are not
  directly readable: the hand-off format is ONNX, exported once in Python as above.
