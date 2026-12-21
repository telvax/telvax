//! Device-resident `Tensor[f32, ..]` values and their native kernels (#592).
//!
//! Every test is a single function so the process-wide GPU's transfer counters cannot be changed
//! by another test running in parallel. The host interpreter is the correctness reference.
#![cfg(feature = "gpu")]

use std::sync::Arc;

use telvax_runtime::{Device, DeviceTensor, Interp, TensorVal, Value, gpu};

fn load(src: &str, device: Device) -> Interp {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    let interp = Interp::new(hir).expect("globals should initialise");
    interp.set_device(device);
    interp
}

fn f32s(shape: &[usize], data: &[f32]) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(shape.to_vec(), data.to_vec())))
}

fn tensor(v: Value) -> Vec<f32> {
    match v {
        Value::Tensor(t) => t.to_f32_vec(),
        other => panic!("expected a host tensor, got {other:?}"),
    }
}

fn device(v: Value) -> Arc<DeviceTensor> {
    match v {
        Value::Native(telvax_runtime::Native::DeviceTensor(t)) => t,
        other => panic!("expected a device tensor, got {other:?}"),
    }
}

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed % 31) as f32 - 15.0) / 9.0)
        .collect()
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 2e-4 * (1.0 + x.abs()), "{x} vs {y}");
    }
}

const SRC: &str = r#"
fn add(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.add(a, b)

fn mul(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.mul(a, b)

fn scale(a: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.scale(a, 2.5)

fn mm(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.matmul(a, b)

fn dadd(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.add(std.tensor.to_device(a), std.tensor.to_device(b))

fn dmul(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.mul(std.tensor.to_device(a), std.tensor.to_device(b))

fn dscale(a: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.scale(std.tensor.to_device(a), 2.5)

fn dmm(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.matmul(std.tensor.to_device(a), std.tensor.to_device(b))

fn host(t: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.to_host(t)

fn chain(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.matmul(std.tensor.scale(std.tensor.add(std.tensor.to_device(a), std.tensor.to_device(b)), 0.5), std.tensor.to_device(b))
"#;

#[test]
fn device_kernels_match_the_interpreter_and_never_copy_implicitly() {
    let gpu = gpu::global().expect("a GPU adapter is needed for this test");
    let cpu = load(SRC, Device::Cpu);
    let on_gpu = load(SRC, Device::Gpu);
    let a = f32s(&[4, 4], &data(16, 13));
    let b = f32s(&[4, 4], &data(16, 7));

    // The same seed, the same program, two paths: the interpreter on host buffers is the reference.
    for (host_fn, device_fn) in [
        ("add", "dadd"),
        ("mul", "dmul"),
        ("scale", "dscale"),
        ("mm", "dmm"),
    ] {
        let args = if host_fn == "scale" {
            vec![a.clone()]
        } else {
            vec![a.clone(), b.clone()]
        };
        let want = tensor(cpu.call(host_fn, args.clone()).unwrap());
        let got = device(on_gpu.call(device_fn, args).unwrap());
        assert!(
            got.is_compute_ready(),
            "{device_fn} did not produce a device buffer"
        );
        let got = tensor(
            on_gpu
                .call(
                    "host",
                    vec![Value::Native(telvax_runtime::Native::DeviceTensor(got))],
                )
                .unwrap(),
        );
        close(&want, &got);
    }

    // Chained operations that start with a host tensor keep their intermediates on the device.
    let want_chain = tensor(
        cpu.call(
            "mm",
            vec![
                f32s(
                    &[4, 4],
                    &data(16, 13)
                        .iter()
                        .zip(&data(16, 7))
                        .map(|(x, y)| (*x + *y) * 0.5)
                        .collect::<Vec<_>>(),
                ),
                b.clone(),
            ],
        )
        .unwrap(),
    );
    let got_chain = device(on_gpu.call("chain", vec![a.clone(), b.clone()]).unwrap());
    let got_chain = tensor(
        on_gpu
            .call(
                "host",
                vec![Value::Native(telvax_runtime::Native::DeviceTensor(
                    got_chain,
                ))],
            )
            .unwrap(),
    );
    close(&want_chain, &got_chain);

    // Pointer identity and transfer counts: kernels allocate new device buffers and do not bring
    // data back. Only `to_host` crosses the bus in the device-to-host direction.
    let before = gpu.transfers();
    let x = DeviceTensor::from_host(&gpu, vec![4, 4], &data(16, 3)).unwrap();
    let y = DeviceTensor::from_host(&gpu, vec![4, 4], &data(16, 5)).unwrap();
    let after_uploads = gpu.transfers();
    assert_eq!(after_uploads.0 - before.0, 2, "explicit uploads");
    assert_eq!(after_uploads.1 - before.1, 0, "no implicit download");

    let (px, py) = (x.device_ptr(), y.device_ptr());
    let z = x.add(&y).unwrap();
    let z2 = z.mul(&x).unwrap();
    let z3 = z2.scale(0.25).unwrap();
    let z4 = z3.matmul(&y).unwrap();
    assert_eq!(x.device_ptr(), px, "input pointer changed");
    assert_eq!(y.device_ptr(), py, "input pointer changed");
    assert_ne!(z.device_ptr(), px, "add reused an input buffer");
    assert_eq!(gpu.transfers(), after_uploads, "a kernel crossed the bus");
    let out = z4.to_host().unwrap();
    let after = gpu.transfers();
    assert_eq!(after.0 - after_uploads.0, 0, "to_host uploaded data");
    assert_eq!(after.1 - after_uploads.1, 1, "to_host must download once");

    let want = tensor(
        cpu.call(
            "mm",
            vec![
                f32s(
                    &[4, 4],
                    &data(16, 3)
                        .iter()
                        .zip(&data(16, 5))
                        .map(|(p, q)| (*p + *q) * *p * 0.25)
                        .collect::<Vec<_>>(),
                ),
                f32s(&[4, 4], &data(16, 5)),
            ],
        )
        .unwrap(),
    );
    close(&want, &out);
}

#[test]
fn adopted_cuda_pointer_is_carried_without_a_copy_and_refuses_kernels() {
    // A foreign pointer is adopted as-is: no allocation, no upload, no device change.
    let t = DeviceTensor::from_ptr(vec![4, 4], 0xdead_beef, telvax_runtime::DeviceKind::Cuda);
    assert_eq!(t.device_ptr(), 0xdead_beef);
    assert_eq!(t.shape(), &[4, 4]);
    assert_eq!(t.device(), telvax_runtime::DeviceKind::Cuda);
    assert!(!t.is_compute_ready());
    assert!(
        t.add(&t).is_err(),
        "kernels must not run on a foreign pointer"
    );
    assert!(
        t.to_host().is_err(),
        "to_host must not silently copy a foreign pointer"
    );
}
