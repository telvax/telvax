//! `std.image`: decode JPEG and PNG into `Tensor[f32, H, W, 3]`, resize and normalize them.
//!
//! A decoded pixel is `f32` in `0..=1`, in RGB order; an alpha channel is dropped and an EXIF
//! orientation is applied. The format is sniffed from the bytes, so a file extension is never
//! trusted. `load` and `decode` return `Err` values naming the path or the bytes when a file is
//! corrupt or unsupported; `resize` and `normalize` report a bad argument as an error that names
//! it, never as a panic.

use std::io::Cursor;
use std::sync::Arc;

use arrow::datatypes::DataType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder as _, ImageFormat, ImageReader, Limits};

use crate::interp::RuntimeError;
use crate::std_impl::{want_floats, want_i64, want_str};
use crate::value::{Native, TensorVal, Value};

type Res = Result<Value, RuntimeError>;

/// The largest image accepted: 100 MB, whether that is the file read or the `f32` RGB tensor made
/// from it. A small compressed file can decode to a huge buffer, so both are checked.
const MAX_BYTES: u64 = 100 * 1024 * 1024;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn ok(v: Value) -> Value {
    Value::Ok(Box::new(v))
}

fn fail(msg: impl Into<String>) -> Value {
    Value::Err(Box::new(Value::str(msg.into())))
}

fn tensor(shape: Vec<usize>, data: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(shape, data)))
}

/// The number of `f32`s in an RGB tensor of `(width, height)`, or an error when that would take
/// more than `MAX_BYTES`. `width * height * 3 * 4` is checked without overflowing.
fn pixel_count(width: u64, height: u64) -> Result<usize, String> {
    let count = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "the image dimensions overflow".to_string())?;
    if count > MAX_BYTES {
        return Err(format!(
            "the image needs {count} bytes as f32 RGB, over the {MAX_BYTES} byte limit"
        ));
    }
    Ok((count / 4) as usize)
}

/// Decode JPEG or PNG bytes, applying EXIF orientation, with limits that stop a decompression
/// bomb before it allocates more than `MAX_BYTES`.
fn decode_image(bytes: &[u8]) -> Result<DynamicImage, String> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err(format!(
            "the file is {} bytes, over the {MAX_BYTES} byte limit",
            bytes.len()
        ));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot read the image header: {e}"))?;
    let format = reader.format().ok_or_else(|| {
        "not a JPEG or PNG image: only these two formats are supported".to_string()
    })?;
    if !matches!(format, ImageFormat::Jpeg | ImageFormat::Png) {
        return Err(format!(
            "unsupported image format `{format:?}`; only JPEG and PNG are supported"
        ));
    }
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_BYTES);
    reader.limits(limits);
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| format!("cannot read the image: {e}"))?;
    let orientation = decoder
        .orientation()
        .map_err(|e| format!("cannot read the image orientation: {e}"))?;
    let mut image =
        DynamicImage::from_decoder(decoder).map_err(|e| format!("cannot decode the image: {e}"))?;
    pixel_count(u64::from(image.width()), u64::from(image.height()))?;
    if orientation != Orientation::NoTransforms {
        image.apply_orientation(orientation);
    }
    Ok(image)
}

/// Drop alpha and turn each 8-bit channel into `f32` in `0..=1`, in row-major `[H, W, 3]` order.
fn rgb_tensor(image: DynamicImage) -> Value {
    let rgb = image.into_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let pixels = rgb.as_raw().iter().map(|x| f32::from(*x) / 255.0).collect();
    tensor(vec![height, width, 3], pixels)
}

/// The height, width and pixels of an image-tensor argument, with the checks the checker cannot
/// make at run time (it knows the shape from the type, not the value).
fn image_tensor<'a>(v: &'a Value, name: &str) -> Result<(usize, usize, &'a [f32]), RuntimeError> {
    let Value::Tensor(t) = v else {
        return err(format!(
            "std.image.{name}: argument 1 must be a `Tensor[f32, H, W, 3]`, found {}",
            v.type_name()
        ));
    };
    if t.shape.len() != 3 || t.shape[2] != 3 || t.shape[0] == 0 || t.shape[1] == 0 {
        return err(format!(
            "std.image.{name}: argument 1 must have shape [H, W, 3] with H and W positive, found {:?}",
            t.shape
        ));
    }
    if t.dtype() != &DataType::Float32 {
        return err(format!(
            "std.image.{name}: argument 1 must have f32 elements, found {}",
            t.dtype()
        ));
    }
    let Some(pixels) = t.f32_slice() else {
        return err(format!("std.image.{name}: argument 1 has no f32 pixels"));
    };
    Ok((t.shape[0], t.shape[1], pixels))
}

/// Bilinear sampling with pixel centres: source coordinate `(x + 0.5) * W / width - 0.5`, clamped
/// to the edge pixels. The same convention in both axes is what Pillow's bilinear resize uses.
fn resize(t: &Value, width: &Value, height: &Value) -> Res {
    let (h, w, src) = image_tensor(t, "resize")?;
    let width = want_i64(width)?;
    let height = want_i64(height)?;
    if width < 1 || height < 1 {
        return err(format!(
            "std.image.resize: `width` and `height` must be positive, found {width} and {height}"
        ));
    }
    let (nw, nh) = (width as usize, height as usize);
    let count = pixel_count(width as u64, height as u64).map_err(RuntimeError::new)?;
    let axis = |i: usize, len: usize, out: usize| -> (usize, usize, f64) {
        let p = ((i as f64 + 0.5) * len as f64 / out as f64 - 0.5).clamp(0.0, (len - 1) as f64);
        let lo = p.floor() as usize;
        (lo, (lo + 1).min(len - 1), p - lo as f64)
    };
    let mut out = Vec::with_capacity(count);
    for y in 0..nh {
        let (y0, y1, fy) = axis(y, h, nh);
        for x in 0..nw {
            let (x0, x1, fx) = axis(x, w, nw);
            for c in 0..3 {
                let p00 = f64::from(src[(y0 * w + x0) * 3 + c]);
                let p01 = f64::from(src[(y0 * w + x1) * 3 + c]);
                let p10 = f64::from(src[(y1 * w + x0) * 3 + c]);
                let p11 = f64::from(src[(y1 * w + x1) * 3 + c]);
                out.push(
                    ((1.0 - fx) * (1.0 - fy) * p00
                        + fx * (1.0 - fy) * p01
                        + (1.0 - fx) * fy * p10
                        + fx * fy * p11) as f32,
                );
            }
        }
    }
    Ok(tensor(vec![nh, nw, 3], out))
}

/// `(t - mean) / std` for each of the three channels.
fn normalize(t: &Value, mean: &Value, std: &Value) -> Res {
    let (h, w, src) = image_tensor(t, "normalize")?;
    let mean = want_floats(mean)
        .map_err(|e| RuntimeError::new(format!("std.image.normalize: argument 2 (mean): {e}")))?;
    let std = want_floats(std)
        .map_err(|e| RuntimeError::new(format!("std.image.normalize: argument 3 (std): {e}")))?;
    if mean.len() != 3 {
        return err(format!(
            "std.image.normalize: argument 2 (mean) has {} value(s); it needs exactly 3",
            mean.len()
        ));
    }
    if std.len() != 3 {
        return err(format!(
            "std.image.normalize: argument 3 (std) has {} value(s); it needs exactly 3",
            std.len()
        ));
    }
    for (i, m) in mean.iter().enumerate() {
        if !m.is_finite() {
            return err(format!(
                "std.image.normalize: argument 2 (mean)[{i}] must be finite, found {m}"
            ));
        }
    }
    for (i, s) in std.iter().enumerate() {
        if !s.is_finite() || *s <= 0.0 {
            return err(format!(
                "std.image.normalize: argument 3 (std)[{i}] must be positive and finite, found {s}"
            ));
        }
    }
    let out = src
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| (0..3).map(|c| ((f64::from(p[c]) - mean[c]) / std[c]) as f32))
        .collect();
    Ok(tensor(vec![h, w, 3], out))
}

pub fn call(name: &str, args: &[Value]) -> Res {
    match name {
        "std::image::load" => {
            let path = want_str(&args[0])?;
            Ok(match std::fs::read(&*path) {
                Ok(bytes) => match decode_image(&bytes) {
                    Ok(image) => ok(rgb_tensor(image)),
                    Err(e) => fail(format!("std.image.load({path}): {e}")),
                },
                Err(e) => fail(format!("std.image.load({path}): cannot read the file: {e}")),
            })
        }
        "std::image::decode" => {
            let Value::Native(Native::Bytes(bytes)) = &args[0] else {
                return err(format!(
                    "std.image.decode: argument 1 must be `Bytes`, found {}",
                    args[0].type_name()
                ));
            };
            Ok(match decode_image(bytes) {
                Ok(image) => ok(rgb_tensor(image)),
                Err(e) => fail(format!("std.image.decode: {e}")),
            })
        }
        "std::image::resize" => resize(&args[0], &args[1], &args[2]),
        "std::image::normalize" => normalize(&args[0], &args[1], &args[2]),
        _ => err(format!(
            "std.image has no function `{}`",
            name.split("::").last().unwrap_or(name)
        )),
    }
}
