# Fruit classification: from the Kaggle notebook to Telvax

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
| `classify.tvx` | The full program: `std.image.load(...).resize(160,160)` + `std.image.normalize` with ImageNet mean/std, `std.onnx.load`/`run` for pooled features, `learn.linear.fit_logistic`/`predict_logistic` for the head, `std.ml` metrics, and `POST /predict`. |
| `classify_light.tvx` | The same program in the light syntax of RFC 0032: short std module names and inferred parameter/result types. Running `main` writes an identical `telvax_result.json`. |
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
#    The graph must take NHWC float32 [1,160,160,3] and output one pooled vector,
#    float32 [1,1280]. Name the input "input" and the output "features", or change
#    the two names in classify.tvx's `features()` to match your graph.
```

`std.image` produces `Tensor[f32, H, W, 3]` in RGB order, pixels in `0..=1`; after
`normalize` this example builds the ONNX input as
`std.onnx.floats(std.tensor.to_vec(x), [1, 160, 160, 3])` — **NHWC**, batch of one. The
Python baseline feeds ONNX Runtime the identical layout. If you export an NCHW model
instead, transpose the pixels in `preprocess()` (or bake the transpose into the ONNX
graph, as `prepare.py` does) and document it in your copy of this example.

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
