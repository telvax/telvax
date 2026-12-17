# Running pretrained models (ONNX)

Telvax runs a model exported to the [ONNX](https://onnx.ai) format with `std.onnx`, and turns text into the ids the model
reads with `std.tokenize`. A model trained with PyTorch or Hugging Face Transformers is exported once, with Optimum, and
then it needs no Python: the program, the model and a tokenizer file are all it takes. Translation (MarianMT) and
named entities (BERT, DistilBERT) are packages written in Telvax over these two modules.

## The build

Install the normal `telvax` binary (the one from [the install guide](install.md)) and then add the ONNX Runtime
capability once, with `tvpm`:

```sh
tvpm install onnx-runtime          # the version that matches your telvax binary, for your platform
tvpm caps                          # shows onnx-runtime 1.32.0 and its install path
```

`std.onnx` and `std.tokenize` load that shared library at run time instead of linking it into the binary. Calling
either module without the capability installed is a normal run-time error that names `tvpm install onnx-runtime`;
it is not a build-time error. `telvax` and `telvax-lite` are the only executables you need. The library is installed
under `~/.telvax/caps/<target>/onnx-runtime-<version>/`, or under `TELVAX_CAP_PATH` when set. `tvpm` downloads it over
HTTPS, checks the `.sha256`, and refuses a library for another target or another ONNX Runtime minor version. See
[the CLI reference](../reference/cli.md#native-capabilities).

> **Deprecated:** the separate `telvax-onnx` build is a transitional asset. It stays for one release and will then be
> removed. Switch to the normal binary plus `tvpm install onnx-runtime`: it avoids the old static link, with its glibc
> and libstdc++ compatibility problems, and downloads the runtime only for the platforms that use it. The
> `ghcr.io/telvax/telvax:<version>-onnx` image remains during the transition.

The x86-64 builds require a CPU with the
[x86-64-v3](https://en.wikipedia.org/wiki/X86-64#Microarchitecture_levels) instruction set (Haswell/Excavator or newer):
that is the baseline of the prebuilt ONNX Runtime binaries used by `ort`.

Intel Macs have no published capability: `ort` dropped its `x86_64-apple-darwin` prebuilt library in 2.0.0-rc.11 and
still has none in rc.15. On an Intel Mac, build from source with the `onnx` feature (or supply your own Intel ONNX
Runtime dylib and use ort's `load-dynamic` mode):

```sh
cargo install telvax_cli --features onnx
```

## Export a model

```sh
pip install "optimum[onnxruntime]" transformers sentencepiece torch
optimum-cli export onnx --model Helsinki-NLP/opus-mt-en-es --task text2text-generation-with-past models/en-es
optimum-cli export onnx --model dslim/distilbert-NER --task token-classification models/ner
```

This is done once, in Python, to make the files; nothing of Python runs afterwards.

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
* For several images, `std.tensor.stack(images)` makes one batch tensor and `model.run_batch(t)` classifies it in one
  ONNX Runtime call, returning the first output with one row per image in list order.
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
