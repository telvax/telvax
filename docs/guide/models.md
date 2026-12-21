# Running pretrained models (ONNX)

Telvax runs a model exported to the [ONNX](https://onnx.ai) format with `std.onnx`, and turns text into the ids the model
reads with `std.tokenize`. A model trained with PyTorch or Hugging Face Transformers is exported once, with Optimum, and
then it needs no Python: the program, the model and a tokenizer file are all it takes. Translation (MarianMT) and
named entities (BERT, DistilBERT) are packages written in Telvax over these two modules.

## The runtime and the capability

`std.onnx` and `std.tokenize` are part of the normal `telvax` binary: the signatures are always there and the
program checks as usual. ONNX Runtime itself is not linked into the binary. The first time a model is used, Telvax
loads the shared library from `TELVAX_CAP_PATH` (a file or a directory) or, by default, from

```sh
~/.telvax/caps/<target>/onnx-runtime-<version>/
```

Install it with `tvpm`:

```sh
tvpm install onnx-runtime            # latest compatible artifact for this target
tvpm install onnx-runtime@1.32.0     # a specific version
tvpm caps                            # list installed capabilities and versions
tvpm remove onnx-runtime
```

If no library is installed, or the one found is incompatible, `std.onnx.load` returns an error that says:

```text
std.onnx: ONNX Runtime is not installed; run `tvpm install onnx-runtime`
```

The error also lists every path that was searched and the reason the last one failed. `std.tokenize` needs no
library: tokenizers is pure Rust and stays in the core, so it works in the normal binary even before installing
anything.

The `<target>` directory is the Rust target triple of your binary (for example `aarch64-unknown-linux-gnu`), and
`<version>` is the ONNX Runtime minor version `ort` was built for (`1.32.0` in this release); a different installed
version is still tried, and `ort` checks the library's own version before accepting it.

### The transitional static build

> **Deprecated:** the separate `telvax-onnx` build is a transitional asset. It stays for one release and will then be
> removed. Switch to the normal binary plus `tvpm install onnx-runtime`: it avoids the old static link, with its glibc
> and libstdc++ compatibility problems, and downloads the runtime only for the platforms that use it. The
> `ghcr.io/telvax/telvax:<version>-onnx` image remains during the transition.

Until `telvax-onnx` is removed, the `onnx` Cargo feature still links ONNX Runtime into the binary at build time.
Build it with the dynamic capability turned off so the two do not conflict:

```sh
cargo build -p telvax_cli --no-default-features --features live,tables,onnx
```

The `telvax-onnx-*` release assets and the `ghcr.io/telvax/telvax:<version>-onnx` image still come from that build;
they are deprecated. New programs should use the normal binary plus `tvpm install onnx-runtime`. Docker images get
the capability with a build arg, and Colab installs the normal binary and then runs `tvpm install onnx-runtime`.

On Windows, the static archive contains `telvax.exe` and `tvpm.exe`. The x86-64 builds require a CPU with the
[x86-64-v3](https://en.wikipedia.org/wiki/X86-64#Microarchitecture_levels) instruction set (Haswell/Excavator or newer):
that is the baseline of the prebuilt ONNX Runtime binaries used by `ort`.

Intel Macs are not in the release: `ort` dropped its `x86_64-apple-darwin` prebuilt library in 2.0.0-rc.11 and still has
none in rc.15. With the normal binary, supply your own Intel ONNX Runtime dylib and point `TELVAX_CAP_PATH` at it; the
static build above is no longer needed for that:

```sh
TELVAX_CAP_PATH=/path/to/libonnxruntime.dylib telvax run app.tvx main
```

## Export a model

```sh
pip install "optimum[onnxruntime]" transformers sentencepiece torch
optimum-cli export onnx --model Helsinki-NLP/opus-mt-en-es --task text2text-generation-with-past models/en-es
optimum-cli export onnx --model dslim/distilbert-NER --task token-classification models/ner
```

This is done once, in Python, to make the files; nothing of Python runs afterwards.

## Image preprocessing parity with Python

A migrated image pipeline often preprocesses with Pillow or `tf.image` before feeding an ONNX model. `std.image`
produces the same tensor as `tf.image.resize` with its default `antialias=False`, and its `normalize` uses the
same arithmetic. The table below is the measured comparison on the Kaggle fruit benchmark (real 200x200 and
non-square JPEG/PNG sources resized to 160x160, ImageNet mean/std, NHWC `f32`); the deltas are the largest
absolute per-pixel difference seen over 12 images, in 8-bit levels unless noted.

| Step | Telvax | Python reference | Measured difference |
|---|---|---|---|
| decode | RGB `f32`, byte/255 | Pillow `convert("RGB")`, `np.asarray / 255` | exact for PNG; JPEG decoder-level (a few /255) |
| `normalize` | `(t - mean) / std` in `f64`, one cast to `f32` | the same in `float32` | one `f32` ulp: 2.4e-7 in normalized units |
| `resize`, upscale | centre-aligned bilinear in `f64`, one cast | Pillow BILINEAR | at most 1/255 (Pillow rounds its output to 8 bits) |
| `resize`, downscale | centre-aligned bilinear in `f64`, one cast | Pillow BILINEAR | up to ~80/255 on the fruit images |

The last row explains the small accuracy gap between the two fruit-classification pipelines. `std.image.resize`
matches `tf.image.resize(..., method="bilinear", antialias=False)` to 0.0025/255 (pure `f32` rounding), while
Pillow's BILINEAR **widens the filter by the reduction factor when shrinking**, i.e. it antialiases: Pillow's
output matches `tf.image.resize(..., antialias=True)` to 1/255. So Telvax and the Pillow baseline use two
different but equally valid resamplers, and the downscale difference feeds through the frozen backbone and the
head fit into a small accuracy delta. Channel order (RGB, NHWC) and `normalize` are not the cause.

To line up the numbers across the two pipelines:

* To reproduce Telvax in Python, resize with `tf.image.resize(x, (160, 160), method="bilinear", antialias=False)`.
  Normalize in `float32`; the one-ulp `normalize` difference is negligible.
* To reproduce a Pillow baseline in Telvax, resize with Pillow on the Python side before exporting the images,
  and treat the resulting pixels as the fixture. The `resize` kernel itself is deterministic: a 4x4 tensor whose
  flat channel values are `j/48` resized to 2x2 gives
  `[[0.15625, 0.177083, 0.197917], [0.28125, 0.302083, 0.322917]], [[0.65625, 0.677083, 0.697917], [0.78125,
  0.802083, 0.822917]]`; a regression test in `runtime/tests/image.rs` checks this tensor, and
  `docs/guide/images.md` documents the interpolation convention.

## `std.onnx` and `std.tokenize`

```telvax
from std.onnx import OnnxModel

fn main() -> Result[Text, Text]:
    let model = std.onnx.load("models/classifier.onnx")?
    std.io.println(std.json.stringify(model.inputs()))    # [["input", "float32", [1, 16, 96]]]
    let x = std.onnx.floats(values, [1, 16, 96])
    let out = model.run({"input": x})?
    Ok(f"{out["scores"].floats()}")
```

* `std.onnx.load(path)` gives a model; `inputs()` and `outputs()` list each name, element type and shape.
* `model.run({name: value})` gives the outputs by name. A value is an `OnnxValue`, a tensor kept as ONNX Runtime has it,
  so an output can go back in as an input (the key-value cache of a decoder) without passing through Telvax lists.
  `std.onnx.ints` and `std.onnx.floats` make one from a list and a shape; `std.onnx.from_tensor(t)` wraps an f32
  `Tensor` without copying its buffer; `floats()`, `ints()` and `shape()` read one.
* For several images, `std.tensor.stack(images)` makes one batch tensor and `model.run_batch(t, chunk?)` classifies it
  in ONNX Runtime calls of `chunk` rows, returning the first output with one row per image in list order. Omitting
  `chunk` picks one from the tensor shape (about 16 MB of input per call, clamped to 32-128 rows); `0` means one call
  over the whole batch. Fewer calls save dispatch but cost more to stack and split, so 32-128 is the range to start
  tuning in: on the Kaggle fruit split one call over 5000 images was 2x slower than chunks of 64 (#581).
  `out.rows(width)` splits the contiguous f32 buffer into feature rows natively, without a `floats()` + `slice`
  loop in the interpreter (#580).
* `top_k` and `take_rows` run on a value natively: the best tokens over a vocabulary of 60,000 at each step of a beam
  search, and the reordering of the beams.
* `std.tokenize.load("tokenizer.json")` reads the file Hugging Face models ship; `std.tokenize.sentencepiece(model,
  vocab)` reads a SentencePiece model, as MarianMT has. `encode(text)` gives the `ids()`, `tokens()`, `offsets()` and
  `words()`, and `decode(ids)` turns ids into text.

## The packages

| Package | What it does | Checked against |
|---|---|---|
| [`marian`](https://github.com/telvax/marian) | `load(dir)` and `translate(translator, text)` for the `opus-mt` models, with the beam search of `generate` | `transformers`: 50 of 50 sentences identical, English to Spanish |
| [`ner`](https://github.com/telvax/ner) | `load(dir, rename)` and `entities(recognizer, text)`, the `simple` aggregation of the token-classification pipeline | `transformers`: the same spans, labels and scores (four decimals) |

The two read a folder written by `optimum-cli export onnx`, download nothing, and are made by the Telvax standard library
only. They are the ones the ports of `model-multilingual-translator` and `personal-data-pseudonymizer` use.

## How fast

Measured end to end on 2 cores, median of 5, model loading included, against the same program in Python
(`transformers` on PyTorch, CPU):

| Program | Python | Telvax |
|---|---|---|
| Translate 50 sentences, English to Spanish | 29.8 s | 14.1 s |
| Pseudonymize a text (a BERT model for names and places) | 5.21 s | 0.68 s |

The numbers depend on the machine and the model; the scripts are in `benchmarks/ports/` of the repository.
