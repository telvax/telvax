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

```telvax ignore
from std.onnx import OnnxModel

fn main() -> Result[Text, Text]:
    model = std.onnx.load("models/classifier.onnx")?
    std.io.println(std.json.stringify(model.inputs()))    # [["input", "float32", [1, 16, 96]]]
    x = std.onnx.floats(values, [1, 16, 96])
    out = model.run({"input": x})?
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

## Device-resident tensors and Telvax's own kernels

`std.onnx` runs a whole model through a provider (RFC 0038). For arithmetic written in Telvax itself,
a tensor can also stay on the GPU from one operation to the next. This needs a build with the `gpu`
feature (`wgpu`: Vulkan on Linux and Windows, Metal on macOS, DirectX where available):

```telvax
fn forward(a, b):
    x = std.tensor.to_device(a)  # the one host-to-device copy
    y = std.tensor.to_device(b)
    std.tensor.matmul(std.tensor.scale(std.tensor.add(x, y), 0.5), y)

fn main():
    a = tensor.from_rows([[1.0, 2.0], [3.0, 4.0]])
    b = tensor.from_rows([[1.0, 0.0], [0.0, 1.0]])
    print(forward(a, b))
```

`to_device` gives a tensor whose elements live in a device buffer. The native value records its
shape, the device that owns the buffer and a device address (an opaque handle for a buffer Telvax
allocated, or a real CUDA/DLPack pointer for one it adopted). Cloning shares the buffer. The
kernels below keep operands and results on that buffer; a chained expression keeps its
intermediates there too:

| Operation | Kernel |
|---|---|
| `std.tensor.add`, `std.tensor.mul` | one `f32` per output element, element-wise |
| `std.tensor.scale` | every element times a scalar |
| `std.tensor.matmul` | row-major `[M, K] x [K, N]` (or `[K]`), tiled `f32` product |
| `std.tensor.sub`, `div`, `relu`, `sigmoid`, `softmax` | also available on device buffers |

The interpreter on host buffers is the correctness reference: for the same seed the device result
agrees with it to single-precision tolerance (the CPU path accumulates in `f64`, the device kernels
in `f32`). Run the tests with `cargo test -p telvax_runtime --features gpu --test device_tensor`.

### Device-copy rules

* **`to_device` and `to_host` are the only transfers.** A kernel never copies an operand or an
  intermediate through the host. `telvax build --emit device` prints the kernels and transfers a
  program needs, and names the `std.tensor` call that made a function unsupported.
* **No implicit copy into another API.** A device tensor is a native object, not a host `Tensor`.
  Pass it to a model, a table or JSON only after `std.tensor.to_host(t)`, which is the one explicit
  device-to-host copy. `std.onnx.from_tensor` wraps a host f32 tensor without copying; it does not
  adopt a device tensor.
* **Foreign pointers are carried, not changed.** The Python bridge adopts
  `__cuda_array_interface__` buffers and CUDA DLPack capsules as native device tensors: the
  pointer, device ordinal and shape survive a round trip through a Telvax program unchanged
  (pointer-equality tests cover NumPy, PyTorch and JAX host capsules and a real PyTorch CUDA
  tensor). Telvax does not run kernels on a buffer it did not allocate and does not silently copy
  it to the host: upload explicitly with `telvax.to_device` first. A Telvax-managed wgpu buffer has
  an opaque handle, not a CUDA address, so its `__cuda_array_interface__` and `__dlpack__` are
  refused rather than handing a framework an unusable pointer. Running kernels directly on a
  driver-allocated CUDA buffer needs a CUDA host launcher, which this change does not add; the
  wgpu Vulkan/DX12 kernels are the device path on Windows. This is the same no-silent-copy rule
  CPU DLPack imports already follow.
* **Vulkan covers NVIDIA and AMD.** On Windows and Linux the wgpu Vulkan backend runs the kernels on
  both vendors' GPUs. `cuda_array_interface` is NVIDIA-only; AMD interop goes through DLPack or
  Vulkan. There is no ROCm kernel path until a supported AMD GPU and distribution are chosen (the
  Radeon RX 5600 XT / gfx1010 is outside MIGraphX's supported list). RFC 0038's model providers
  stay in `std.onnx`: this section is about Telvax's own tensor kernels, not model inference.

### Comparison with `std.onnx`

`std.onnx` is a separate path: it runs a whole exported model through ONNX Runtime's execution
providers (`cpu`, `cuda`, `tensorrt`, `directml`, `coreml`, RFC 0038), while these are Telvax's own
f32 tensor kernels. To compare them on the same data, export a tiny model whose single `[256, 256]`
f32 input `x` produces `MatMul(x, x)`:

```sh
python -c "import onnx; from onnx import helper, TensorProto; x=helper.make_tensor_value_info('x',TensorProto.FLOAT,[256,256]); y=helper.make_tensor_value_info('y',TensorProto.FLOAT,[256,256]); g=helper.make_graph([helper.make_node('MatMul',['x','x'],['y'])],'mm',[x],[y]); m=helper.make_model(g,opset_imports=[helper.make_opsetid('',17)]); onnx.save(m,'mm.onnx')"
tvpm install onnx-runtime
TELVAX_ONNX_MODEL=mm.onnx TELVAX_CAP_PATH=/path/to/libonnxruntime.so.1.32.0 \
  cargo run -p telvax_bench --features gpu --bin device_kernels --release
```

The benchmark prints the interpreter, the device-kernel path and `std.onnx` on the same seeded
batch, with the largest absolute difference against `std.onnx`. `TELVAX_ONNX_PROVIDER=cuda`
requires `tvpm install onnx-runtime-cuda` and an NVIDIA GPU; on Windows the provider can be
`directml`. A PyTorch/CUDA tensor can be handed to the device kernels without a host copy through
`telvax.from_dlpack` and a program that returns its input unchanged (pointer-equality round trip),
or uploaded once with `telvax.to_device` for arithmetic.

`telvax build --emit ptx` (with LLVM) emits the equivalent PTX kernels for the CUDA driver API,
and reports every `std.tensor` operation it has no kernel for. The native CPU backend cannot own a
device buffer, so a function using `to_device`/`to_host` reports that construct as unsupported and
stays on the interpreter path; see `docs/design/open-issues.md`.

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

## Gradient checkpointing (activation rematerialization)

`std.autograd.checkpoint(tape, segment)` binds a segment of a training step to a temporary local tape:
only the tensors the segment reads from outside (its captured inputs) and the segment closure are
stored in the outer graph. During `backward`, the segment is re-executed on a fresh local tape, its
adjoints are propagated there, and the local tape is dropped before the reverse walk continues. The
gradients are bit-identical to the uncheckpointed path because the same kernels and adjoints run in
the same order; `no_grad` and `freeze` compose with it.

The trade-off is activation memory for recomputation time. On a 4-block `[4 -> 4]` CPU fixture
(`autograd::tests::checkpoint_reduces_retained_activations_with_bit_parity`, 2 vCPU aarch64,
debug build, best of 3):

| Recording | Graph nodes | Retained activation bytes | Forward + backward |
|---|---:|---:|---:|
| plain | 14 | 3688 | 736 us |
| all 4 blocks checkpointed | 9 | 2408 (-35%) | 1056 us (+43%) |

The saving grows with the number of checkpointed blocks and with the activation size of each block,
because intermediate results are never retained in the outer tape; the cost is one extra forward pass
over each checkpointed segment during `backward`. For a real decoder with long sequences, checkpoint
alternating transformer blocks instead of every linear layer to balance VRAM against step time.

Peak VRAM reduction on a GPU decoder and native MLIR lowering of checkpointed segments are not
measured yet: device-resident autograd is deferred to RFC 0049 / #622, and the native backend still
diagnoses `std.autograd` / `std.optim` calls as unsupported. See `docs/design/status.md`.
