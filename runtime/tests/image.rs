//! `std.image` end to end: decode PNG/JPEG against Pillow, resize and normalize against NumPy,
//! and check that every failure is an `Err` or a named error, never a panic.

use std::path::PathBuf;

use telvax_runtime::{Caps, Interp, Value};

/// A 1x1 blue PNG, in base64, so `decode` can be tested with no filesystem capability at all.
const ONE_PIXEL_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgaPgPAAIDAYAkYfWXAAAAAElFTkSuQmCC";

const PROGRAM: &str = r#"
import std.bytes.Bytes

fn load(path: Text) -> Result[Tensor[f32, 3, 4, 3], Text]:
    return std.image.load(path)

fn load_exif(path: Text) -> Result[Tensor[f32, 3, 2, 3], Text]:
    return std.image.load(path)

fn decode_one_pixel() -> Result[Tensor[f32, 1, 1, 3], Text]:
    let bytes = std.encoding.from_base64("PLACEHOLDER").unwrap()
    return std.image.decode(bytes)

fn decode_bytes(bytes: Bytes) -> Result[Tensor[f32, H, W, 3], Text]:
    return std.image.decode(bytes)

fn resize(t: Tensor[f32, H, W, 3], width: Int, height: Int) -> Tensor[f32, height, width, 3]:
    return std.image.resize(t, width, height)

fn normalize(t: Tensor[f32, H, W, 3], mean: List[Float], dev: List[Float]) -> Tensor[f32, H, W, 3]:
    return std.image.normalize(t, mean, dev)
"#;

fn program() -> &'static str {
    // The base64 literal is filled in here so the Telvax source above stays readable.
    Box::leak(
        PROGRAM
            .replace("PLACEHOLDER", ONE_PIXEL_PNG)
            .into_boxed_str(),
    )
}

fn interp(caps: Caps) -> Interp {
    let (ast, perrs) = telvax_parser::parse(program());
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::with_caps(hir, false, caps).expect("globals should initialise")
}

fn run(i: &Interp, f: &str, args: Vec<Value>) -> Value {
    i.call(f, args)
        .unwrap_or_else(|e| panic!("{f} failed with a runtime error: {e}"))
}

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
        .to_str()
        .unwrap()
        .to_string()
}

fn ok(v: Value) -> Value {
    match v {
        Value::Ok(v) => *v,
        other => panic!("expected Ok, found {other:?}"),
    }
}

fn err(v: Value) -> String {
    match v {
        Value::Err(e) => match *e {
            Value::Str(s) => s.to_string(),
            other => panic!("expected a Text error, found {other:?}"),
        },
        other => panic!("expected Err, found {other:?}"),
    }
}

fn tensor(v: Value) -> (Vec<usize>, Vec<f32>) {
    match v {
        Value::Tensor(t) => (t.shape.clone(), t.f32_slice().unwrap().to_vec()),
        other => panic!("expected a Tensor, found {other:?}"),
    }
}

fn near(got: &[f32], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: different lengths");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= tol,
            "{what}: pixel {i} is {g}, expected {w}"
        );
    }
}

/// The 4x3 image in `rgb.png`, as Pillow decoded it (channel bytes, row major).
const RGB_BYTES: [u8; 36] = [
    255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 128, 64, 32, 10, 20, 30, 200, 100, 50,
    1, 2, 3, 250, 240, 230, 17, 51, 85, 99, 101, 103,
];

fn rgb_want() -> Vec<f64> {
    RGB_BYTES.iter().map(|b| f64::from(*b) / 255.0).collect()
}

#[test]
fn png_decodes_to_rgb_f32_in_zero_to_one() {
    let (shape, data) = tensor(ok(run(
        &interp(Caps::ALL),
        "load",
        vec![Value::str(fixture("rgb.png"))],
    )));
    assert_eq!(shape, vec![3, 4, 3]);
    assert!(data.iter().all(|x| (0.0..=1.0).contains(x)));
    near(&data, &rgb_want(), 1e-7, "PNG pixels vs Pillow");
}

#[test]
fn jpeg_decodes_to_rgb_f32_close_to_pillow() {
    let (shape, data) = tensor(ok(run(
        &interp(Caps::ALL),
        "load",
        vec![Value::str(fixture("rgb.jpg"))],
    )));
    assert_eq!(shape, vec![3, 4, 3]);
    // JPEG is lossy: the two decoders can differ by a few levels out of 255.
    let jpeg_bytes: [u8; 36] = [
        254, 0, 0, 0, 255, 1, 0, 0, 254, 255, 255, 255, 0, 0, 0, 128, 63, 31, 10, 20, 30, 200, 100,
        50, 0, 2, 3, 250, 240, 230, 17, 51, 88, 100, 101, 103,
    ];
    let want: Vec<f64> = jpeg_bytes.iter().map(|b| f64::from(*b) / 255.0).collect();
    near(&data, &want, 2.0 / 255.0, "JPEG pixels vs Pillow");
}

#[test]
fn alpha_is_dropped() {
    let (shape, data) = tensor(ok(run(
        &interp(Caps::ALL),
        "load",
        vec![Value::str(fixture("rgba.png"))],
    )));
    assert_eq!(shape, vec![3, 4, 3]);
    near(&data, &rgb_want(), 1e-7, "RGBA pixels after dropping alpha");
}

#[test]
fn exif_rotation_is_applied() {
    let (shape, data) = tensor(ok(run(
        &interp(Caps::ALL),
        "load_exif",
        vec![Value::str(fixture("exif_rotated.jpg"))],
    )));
    assert_eq!(shape, vec![3, 2, 3]);
    // Pillow's ImageOps.exif_transpose gives a 2x3 displayed image.
    let want: [u8; 18] = [
        255, 255, 255, 253, 1, 0, 0, 0, 0, 0, 255, 1, 13, 35, 58, 0, 0, 254,
    ];
    let want: Vec<f64> = want.iter().map(|b| f64::from(*b) / 255.0).collect();
    near(&data, &want, 2.0 / 255.0, "EXIF-rotated JPEG vs Pillow");
}

#[test]
fn decode_sniffs_format_and_needs_no_capability() {
    let i = interp(Caps::NONE);
    let (shape, data) = tensor(ok(run(&i, "decode_one_pixel", vec![])));
    assert_eq!(shape, vec![1, 1, 3]);
    near(&data, &[0.0, 128.0 / 255.0, 1.0], 1e-7, "one-pixel PNG");
}

#[test]
fn load_needs_fs_read_but_decode_does_not() {
    let i = interp(Caps::NONE);
    let e = i
        .call("load", vec![Value::str(fixture("rgb.png"))])
        .unwrap_err()
        .to_string();
    assert!(e.contains("fs.read"), "unexpected error: {e}");
    // The same interpreter can still decode bytes from memory.
    let _ = ok(run(&i, "decode_one_pixel", vec![]));
}

#[test]
fn decode_reports_corrupt_and_unsupported_bytes_as_err() {
    let i = interp(Caps::ALL);
    let bytes = |name: &str| {
        Value::Native(telvax_runtime::Native::Bytes(std::sync::Arc::new(
            std::fs::read(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/data")
                    .join(name),
            )
            .unwrap(),
        )))
    };
    let e = err(run(&i, "decode_bytes", vec![bytes("not_image.bin")]));
    assert!(
        e.contains("JPEG") && e.contains("PNG"),
        "unexpected error: {e}"
    );
    let e = err(run(&i, "decode_bytes", vec![bytes("tiny.gif")]));
    assert!(e.contains("Gif"), "unexpected error: {e}");
}

#[test]
fn load_reports_a_missing_or_corrupt_path_as_err() {
    let i = interp(Caps::ALL);
    let e = err(run(
        &i,
        "load",
        vec![Value::str(fixture("does_not_exist.png"))],
    ));
    assert!(e.contains("does_not_exist.png"), "unexpected error: {e}");
    assert!(e.contains("cannot read"), "unexpected error: {e}");
    let e = err(run(&i, "load", vec![Value::str(fixture("not_image.bin"))]));
    assert!(e.contains("not_image.bin"), "unexpected error: {e}");
}

#[test]
fn resize_matches_numpy_bilinear() {
    let i = interp(Caps::ALL);
    let img = ok(run(&i, "load", vec![Value::str(fixture("rgb.png"))]));
    let (shape, data) = tensor(run(&i, "resize", vec![img, Value::Int(6), Value::Int(5)]));
    assert_eq!(shape, vec![5, 6, 3]);
    // NumPy reference, from runtime/tests/data/make_images.py.
    #[rustfmt::skip]
    let want: [f64; 90] = [
        1.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.833333333, 0.166666667, 0.0, 0.166666667, 0.833333333, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0,
        0.6, 0.0, 0.0, 0.400392157, 0.350196078, 0.025098039, 0.169934641, 0.588888889, 0.149673203, 0.046535948, 0.142875817, 0.547581699, 0.464705882, 0.394117647, 0.662745098, 0.91372549, 0.756862745, 0.678431373,
        0.0, 0.0, 0.0, 0.250980392, 0.125490196, 0.062745098, 0.424836601, 0.222222222, 0.124183007, 0.116339869, 0.107189542, 0.118954248, 0.411764706, 0.235294118, 0.156862745, 0.784313725, 0.392156863, 0.196078431,
        0.002352941, 0.004705882, 0.007058824, 0.395686275, 0.334901961, 0.299215686, 0.666797386, 0.579477124, 0.533986928, 0.177908497, 0.236993464, 0.304444444, 0.301176471, 0.272941176, 0.283921569, 0.546666667, 0.394509804, 0.320784314,
        0.003921569, 0.007843137, 0.011764706, 0.492156863, 0.474509804, 0.456862745, 0.828104575, 0.817647059, 0.807189542, 0.218954248, 0.323529412, 0.428104575, 0.22745098, 0.298039216, 0.368627451, 0.388235294, 0.396078431, 0.403921569,
    ];
    near(&data, &want, 1e-5, "bilinear resize vs NumPy");
}

/// A deterministic fixture that pins `resize` to the `tf.image.resize(bilinear,
/// antialias=false)` convention on a *downscale*: source pixel centres at
/// `(i + 0.5) * W / width - 0.5`, clamped to the edge, then plain bilinear.
/// Pillow's `BILINEAR` widens the filter by the reduction factor when shrinking,
/// so it antialiases and produces different pixels; see docs/guide/models.md.
#[test]
fn resize_downscale_matches_tf_image_bilinear_convention() {
    let values = (0..48)
        .map(|j| format!("{:?}", j as f64 / 48.0))
        .collect::<Vec<_>>()
        .join(", ");
    let src = format!(
        r#"
fn fixture() -> Tensor[f32, 4, 4, 3]:
    std.tensor.from_vec([{values}])

fn small() -> Tensor[f32, 2, 2, 3]:
    return std.image.resize(fixture(), 2, 2)
"#
    );
    let (ast, perrs) = telvax_parser::parse(&src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.is_empty(), "check: {diags:?}");
    let i = Interp::new(hir).expect("globals should initialise");
    let (shape, data) = tensor(run(&i, "small", vec![]));
    assert_eq!(shape, vec![2, 2, 3]);

    // Source pixel (y, x, c) is (y * 12 + x * 3 + c) / 48. For a 4 -> 2 resize
    // the centre of output (oy, ox) is (2 * oy + 0.5, 2 * ox + 0.5) in source
    // pixel coordinates, i.e. a 2x2 block averaged with weight 1/4 each.
    let mut want = Vec::new();
    for oy in 0..2 {
        for ox in 0..2 {
            for c in 0..3 {
                let s: f64 = (0..2)
                    .flat_map(|dy| {
                        (0..2).map(move |dx| {
                            ((2 * oy + dy) * 12 + (2 * ox + dx) * 3 + c) as f64 / 48.0
                        })
                    })
                    .sum();
                want.push((s / 4.0) as f32 as f64);
            }
        }
    }
    near(&data, &want, 1e-7, "4x4 -> 2x2 bilinear downscale");
}

#[test]
fn resize_rejects_non_positive_dimensions() {
    let i = interp(Caps::ALL);
    let img = ok(run(&i, "load", vec![Value::str(fixture("rgb.png"))]));
    for (w, h) in [(0, 5), (5, 0), (-1, 5), (5, -1)] {
        let e = i
            .call("resize", vec![img.clone(), Value::Int(w), Value::Int(h)])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("width") && e.contains("height"),
            "unexpected error: {e}"
        );
    }
}

#[test]
fn normalize_matches_numpy() {
    let i = interp(Caps::ALL);
    let img = ok(run(&i, "load", vec![Value::str(fixture("rgb.png"))]));
    let mean = |xs: Vec<f64>| Value::vec(xs.into_iter().map(Value::Float).collect());
    let (shape, data) = tensor(run(
        &i,
        "normalize",
        vec![img, mean(vec![0.1, 0.2, 0.3]), mean(vec![0.5, 0.25, 2.0])],
    ));
    assert_eq!(shape, vec![3, 4, 3]);
    #[rustfmt::skip]
    let want: [f64; 36] = [
        1.8, -0.8, -0.15, -0.2, 3.2, -0.15, -0.2, -0.8, 0.35, 1.8, 3.2, 0.35,
        -0.2, -0.8, -0.15, 0.803921569, 0.203921569, -0.087254902, -0.121568627, -0.48627451, -0.091176471, 1.368627451, 0.768627451, -0.051960784,
        -0.192156863, -0.768627451, -0.144117647, 1.760784314, 2.964705882, 0.300980392, -0.066666667, 0.0, 0.016666667, 0.576470588, 0.784313725, 0.051960784,
    ];
    near(&data, &want, 1e-5, "normalize vs NumPy");
}

#[test]
fn normalize_rejects_bad_lists() {
    let i = interp(Caps::ALL);
    let img = ok(run(&i, "load", vec![Value::str(fixture("rgb.png"))]));
    let list = |xs: Vec<f64>| Value::vec(xs.into_iter().map(Value::Float).collect());
    let cases: [(&str, Vec<f64>, Vec<f64>); 4] = [
        ("mean", vec![0.0, 0.0], vec![1.0, 1.0, 1.0]),
        ("std", vec![0.0, 0.0, 0.0], vec![1.0, 1.0]),
        ("std", vec![0.0, 0.0, 0.0], vec![1.0, 0.0, 1.0]),
        ("mean", vec![f64::NAN, 0.0, 0.0], vec![1.0, 1.0, 1.0]),
    ];
    for (which, mean, std) in cases {
        let e = i
            .call("normalize", vec![img.clone(), list(mean), list(std)])
            .unwrap_err()
            .to_string();
        assert!(e.contains(which), "unexpected error: {e}");
        assert!(e.contains("argument"), "unexpected error: {e}");
    }
}

#[test]
fn decode_rejects_files_over_the_size_limit() {
    // The decoder refuses input before it even looks at the header.
    let i = interp(Caps::ALL);
    let big = std::sync::Arc::new(vec![0u8; 100 * 1024 * 1024 + 1]);
    let e = err(run(
        &i,
        "decode_bytes",
        vec![Value::Native(telvax_runtime::Native::Bytes(big))],
    ));
    assert!(e.contains("byte limit"), "unexpected error: {e}");
}
