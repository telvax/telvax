//! Compare Telvax's device kernels over device-resident tensors with the interpreter (#592).
//!
//! Run with `cargo run -p telvax_bench --features gpu --bin device_kernels --release`.
//! Both paths consume the same seeded data; the interpreter on host buffers is the reference.

use std::sync::Arc;
use std::time::Instant;

use telvax_runtime::{Caps, DeviceTensor, Interp, Native, TensorVal, Value, gpu};

fn load(src: &str) -> Interp {
    let (ast, errs) = telvax_parser::parse(src);
    assert!(errs.is_empty(), "{errs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).expect("globals should initialise")
}

/// `std.onnx` needs the installed ONNX Runtime capability to be discoverable.
fn load_with_caps(src: &str) -> Interp {
    let (ast, errs) = telvax_parser::parse(src);
    assert!(errs.is_empty(), "{errs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::with_caps(hir, false, Caps::ALL).expect("globals should initialise")
}

fn matrix(n: usize, seed: usize) -> Vec<f32> {
    (0..n * n)
        .map(|i| ((i * seed % 97) as f32 - 48.0) / 32.0)
        .collect()
}

fn main() {
    // Static shapes keep the interpreter's typed path in the timing; change both here and in `src`.
    let n: usize = 256;
    let src = r#"
fn net(a: Tensor[f32, 256, 256], b: Tensor[f32, 256, 256], w: Tensor[f32, 256, 256]) -> Tensor[f32, 256, 256]:
    std.tensor.matmul(std.tensor.scale(std.tensor.mul(std.tensor.add(a, b), b), 0.5), w)
"#;
    let a = matrix(n, 13);
    let b = matrix(n, 7);
    let w = matrix(n, 11);
    let gpu = gpu::global().expect("a GPU adapter is needed for this benchmark");
    println!("device: {}", gpu.name());

    let interp = load(src);
    let args = || {
        vec![
            Value::Tensor(Arc::new(TensorVal::from_f32(vec![n, n], a.clone()))),
            Value::Tensor(Arc::new(TensorVal::from_f32(vec![n, n], b.clone()))),
            Value::Tensor(Arc::new(TensorVal::from_f32(vec![n, n], w.clone()))),
        ]
    };

    let t0 = Instant::now();
    let host = interp.call("net", args()).expect("interpreter call");
    let host_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let da = DeviceTensor::from_host(&gpu, vec![n, n], &a).unwrap();
    let db = DeviceTensor::from_host(&gpu, vec![n, n], &b).unwrap();
    let dw = DeviceTensor::from_host(&gpu, vec![n, n], &w).unwrap();
    let d = da
        .add(&db)
        .unwrap()
        .mul(&db)
        .unwrap()
        .scale(0.5)
        .unwrap()
        .matmul(&dw)
        .unwrap();
    let out = d.to_host().unwrap();
    let device_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let want = match host {
        Value::Tensor(t) => t.to_f32_vec(),
        _ => panic!("expected a tensor"),
    };
    let worst = want
        .iter()
        .zip(&out)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!("interpreter: {host_ms:.2} ms");
    println!("device (uploads + 4 kernels + download): {device_ms:.2} ms");
    println!("max absolute difference: {worst:.3e}");

    onnx_compare(&a);
}

/// Compare the same seeded batch on the interpreter, Telvax's own device kernel and `std.onnx`
/// (RFC 0038, #592). Supply a model whose single f32 `[n, n]` input `x` produces `MatMul(x, x)`,
/// for example generated with Python's `onnx` package, and an installed ONNX Runtime capability:
///
/// ```text
/// TELVAX_ONNX_MODEL=mm.onnx TELVAX_CAP_PATH=/path/to/libonnxruntime.so.1.32.0 \
///   cargo run -p telvax_bench --features gpu --bin device_kernels --release
/// ```
///
/// `TELVAX_ONNX_PROVIDER` selects the provider (default `cpu`; `cuda` needs the CUDA capability).
fn onnx_compare(a: &[f32]) {
    let Some(model) = std::env::var_os("TELVAX_ONNX_MODEL") else {
        println!("ONNX comparison: set TELVAX_ONNX_MODEL and TELVAX_CAP_PATH to include std.onnx");
        return;
    };
    const SRC: &str = r#"
from std.onnx import OnnxModel, OnnxValue

fn load(p: Text, provider: Text) -> Result[OnnxModel, Text]:
    return std.onnx.load(p, provider)

fn run(m: OnnxModel, t: Tensor[f32, 256, 256]) -> Result[OnnxValue, Text]:
    return m.run_batch(t)

fn mm(t: Tensor[f32, 256, 256]) -> Tensor[f32, 256, 256]:
    return std.tensor.matmul(t, t)
"#;
    let n = 256;
    let i = load_with_caps(SRC);
    let provider = std::env::var("TELVAX_ONNX_PROVIDER").unwrap_or_else(|_| "cpu".to_string());
    let m = match i
        .call(
            "load",
            vec![
                Value::str(model.to_string_lossy()),
                Value::str(provider.clone()),
            ],
        )
        .expect("std.onnx.load call")
    {
        Value::Ok(v) => *v,
        other => panic!("std.onnx.load({provider}) failed: {other:?}"),
    };
    let arg = || {
        vec![Value::Tensor(Arc::new(TensorVal::from_f32(
            vec![n, n],
            a.to_vec(),
        )))]
    };

    let t0 = Instant::now();
    let host = match i.call("mm", arg()).expect("interpreter mm call") {
        Value::Tensor(t) => t.to_f32_vec(),
        other => panic!("interpreter mm failed: {other:?}"),
    };
    let host_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let gpu = gpu::global().expect("a GPU adapter is needed for this benchmark");
    let t0 = Instant::now();
    let d = DeviceTensor::from_host(&gpu, vec![n, n], a).unwrap();
    let device = d.matmul(&d).unwrap().to_host().unwrap();
    let device_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let mut run_args = vec![m];
    run_args.extend(arg());
    let out = i.call("run", run_args).expect("std.onnx.run_batch call");
    let onnx_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let onnx = match out {
        Value::Ok(v) => match *v {
            Value::Native(Native::OnnxValue(o)) => o
                .f32_slice()
                .expect("the model must return float32")
                .to_vec(),
            other => panic!("std.onnx returned {other:?}, expected an onnx value"),
        },
        other => panic!("std.onnx.run_batch failed: {other:?}"),
    };

    let worst = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max)
    };
    println!("std.onnx ({provider}) mm: {onnx_ms:.2} ms");
    println!(
        "  interpreter mm:       {host_ms:.2} ms, max diff vs std.onnx: {:.3e}",
        worst(&host, &onnx)
    );
    println!(
        "  device mm:            {device_ms:.2} ms, max diff vs std.onnx: {:.3e}",
        worst(&device, &onnx)
    );
}
