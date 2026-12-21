# Images

`std.image` decodes JPEG and PNG into `Tensor[f32, H, W, 3]`: RGB pixels as `f32` in `0..=1`. The format is sniffed
from the bytes, not the file name; EXIF rotation is applied and alpha is dropped. `std.image.load` reads a file and
needs the `fs.read` permission; `std.image.decode` works on `Bytes` already in memory (an uploaded file, for example)
and needs no permission.

The preprocessing of an image can be written entirely in Telvax. This program decodes a one-pixel PNG held in base64,
resizes it and normalizes it:

```telvax
fn main():
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgaPgPAAIDAYAkYfWXAAAAAElFTkSuQmCC"
    let bytes = std.encoding.from_base64(png).unwrap()
    let img = std.image.decode(bytes).unwrap()
    let x = std.image.resize(img, 2, 2)
    let y = std.image.normalize(x, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    print(y.to_vec().len())
```

`resize` is bilinear, with source pixel centres at `(x + 0.5) * W / width - 0.5`, and needs positive dimensions and
three channels. `normalize` applies `(t - mean[c]) / std[c]` to each channel, with three finite means and three
positive standard deviations.

## Native and interpreted execution

`resize` and `normalize` are also **native tensor kernels**: with `telvax build` they compile to
MLIR loops and run without the interpreter. Both kernels do their sampling and arithmetic in `f64`
and round once to `f32`, so their results agree with `telvax run` within `f32` precision; the
differential JIT tests check this on real PNG and JPEG pixels. The checker keeps the output shape
static when the resize dimensions are literals, which is what lets the result flow into other
native tensor operations.

`telvax run` keeps the interpreter path unchanged: it still returns `Err` values for bad
dimensions, list lengths and non-finite values, and still enforces `fs.read` for `load` and the
100 MB limit for both decoding functions. On the native path those guards abort with a message
naming the call, since the native backend has no `Result`. `load` and `decode` themselves are not
lowered yet — their `Result` and symbolic `[H, W, 3]` shape are not native types — so a program
that reads image files still runs in the interpreter. Resize on a tensor whose dimensions are
known only at run time is diagnosed by `telvax build` rather than miscompiled.

A file on disk is loaded the same way, and the tensor goes straight into a model:

```telvax ignore
let img = std.image.load("train/apple/0.jpg")?
let x = std.image.resize(img, 160, 160)
let input = std.onnx.from_tensor(x)   # shares x's buffer; no copy of the pixels
```

Several images make one batch. `stack` joins their buffers once and `run_batch` sends `chunk` rows per model call,
with the output rows coming back in list order. Start with 32-128 rows per call: a whole 5000-image batch in one call
can be slower than per-image `run` because stacking and splitting dominate.

```telvax ignore
fn features(model: OnnxModel, images: List[Tensor[f32, H, W, 3]], width: Int) -> List[List[Float]]:
    let batch = std.tensor.stack(images)
    return model.run_batch(batch).unwrap().rows(width)
```

`rows(width)` takes one output row per image straight from the contiguous buffer; with `floats()` you would have to
`slice` the flat list yourself, copying every float in the interpreter. `run_batch` also takes an optional chunk:
`model.run_batch(batch, 64)` makes calls of 64 rows; omit it to let the runtime pick one from the tensor shape,
or pass `0` for one call over the whole batch.

A folder of images needs no shell step to become a dataset. `std.frame.from_image_dir(root, classes?, limit?)` builds
a `Frame` of `file,label` rows from `root/<class>/*.jpg`, taking the label from the class folder name; `classes` filters
and orders the folders and `limit` caps the files per class. Pass `frame.column("file")` to `std.image.load` and
`frame.column("label")` as the training labels. It needs `fs.read` and does not decode the images.

Both decoding functions return `Err` values naming the path or the bytes when the data is missing, corrupt, of an
unsupported format or over 100 MB. A bad dimension or a bad list of means or standard deviations is an error naming
the argument, never a panic. See the [standard library reference](../reference/std.md#image) for the signatures.
