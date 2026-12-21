//! Compare Telvax's device kernels over device-resident tensors with the interpreter (#592).
//!
//! Run with `cargo run -p telvax_bench --features gpu --bin device_kernels --release`.
//! Both paths consume the same seeded data; the interpreter on host buffers is the reference.

use std::sync::Arc;
use std::time::Instant;

use telvax_runtime::{DeviceTensor, Interp, TensorVal, Value, gpu};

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

    // `std.onnx` is a different path: it runs a whole exported model through an execution provider.
    // Compare with `telvax run --device gpu` on the same batch after `tvpm install onnx-runtime`;
    // the provider benchmark belongs with #487 / RFC 0038, not with these tensor kernels.
}
