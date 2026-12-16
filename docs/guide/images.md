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

A file on disk is loaded the same way, and the tensor goes straight into a model:

```telvax ignore
let img = std.image.load("train/apple/0.jpg")?
let x = std.image.resize(img, 160, 160)
let input = std.onnx.from_tensor(x)   # shares x's buffer; no copy of the pixels
```

Several images make one batch in one model call. `stack` joins their buffers once and the output rows come back in
list order:

```telvax ignore
fn features(model: OnnxModel, images: List[Tensor[f32, H, W, 3]]) -> List[Float]:
    let batch = std.tensor.stack(images)
    return model.run_batch(batch).unwrap().floats()
```

Both decoding functions return `Err` values naming the path or the bytes when the data is missing, corrupt, of an
unsupported format or over 100 MB. A bad dimension or a bad list of means or standard deviations is an error naming
the argument, never a panic. See the [standard library reference](../reference/std.md#image) for the signatures.
