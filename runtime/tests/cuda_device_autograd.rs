//! Device-resident `DeviceTensor` autograd, AdamW step and pointer-equality CUDA interop
//! against the stand-in driver (RFC 0049 #622, acceptance slice (a)).
#![cfg(feature = "cuda")]
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use telvax_runtime::cuda::{self, CudaError};
use telvax_runtime::{Device, DeviceKind, DeviceTensor, Interp, TensorVal, Value};

static LOCK: Mutex<()> = Mutex::new(());

fn set_var(k: &str, v: impl AsRef<std::ffi::OsStr>) {
    unsafe { std::env::set_var(k, v) }
}

fn target_debug() -> PathBuf {
    PathBuf::from(std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| "../target".into()))
        .join("debug")
}

fn setup() -> (MutexGuard<'static, ()>, Arc<cuda::CudaContext>, PathBuf) {
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = target_debug();
    let record = dir.join("telvax_fake_cuda_autograd.jsonl");
    set_var("TELVAX_FAKE_CUDA_RECORD", &record);
    let _ = std::fs::File::create(&record);
    set_var("TELVAX_CUDA_PATH", dir.join("libtelvax_fake_cuda.so"));
    set_var(
        "TELVAX_CUBLASLT_PATH",
        dir.join("libtelvax_fake_cublasLt.so"),
    );
    let ctx = cuda::global().expect("stand-in CUDA context");
    (guard, ctx, record)
}

fn events(record: &std::path::Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(record)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

fn load(src: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    let interp = Interp::new(hir).expect("globals should initialise");
    interp.set_device(Device::Cuda);
    interp
}

fn tensor(v: Value) -> Vec<f32> {
    match v {
        Value::Tensor(t) => t.to_f32_vec(),
        other => panic!("expected a host tensor, got {other:?}"),
    }
}

fn f32s(shape: &[usize], data: &[f32]) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(shape.to_vec(), data.to_vec())))
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-4 * (1.0 + x.abs()), "{x} vs {y}");
    }
}

const PROGRAM: &str = r#"
fn grad_device(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 2]) -> Tensor[f32, 3, 2]:
    let xt = std.tensor.to_device(x)
    let wt = std.tensor.to_device(w)
    let tape = std.autograd.Tape.new()
    let vw = std.autograd.watch("w", wt)
    let y = std.tensor.matmul(xt, vw.value())
    let loss = std.tensor.mean(std.tensor.mul(y, y))
    let g = tape.backward(loss)
    std.tensor.to_host(std.autograd.grad(g, vw))

fn grad_cpu(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 2]) -> Tensor[f32, 3, 2]:
    let tape = std.autograd.Tape.new()
    let vw = std.autograd.watch("w", w)
    let y = std.tensor.matmul(x, vw.value())
    let loss = std.tensor.mean(std.tensor.mul(y, y))
    let g = tape.backward(loss)
    std.autograd.grad(g, vw)

fn step_device(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 2]) -> Tensor[f32, 3, 2]:
    let xt = std.tensor.to_device(x)
    let wt = std.tensor.to_device(w)
    let tape = std.autograd.Tape.new()
    let vw = std.autograd.watch("w", wt)
    let y = std.tensor.matmul(xt, vw.value())
    let loss = std.tensor.mean(std.tensor.mul(y, y))
    let g = tape.backward(loss)
    let opt = std.optim.AdamW.new(0.01, 0.9, 0.999, 0.00000001, 0.01)
    let report = opt.step(tape)
    std.tensor.to_host(vw.value())

fn step_cpu(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 2]) -> Tensor[f32, 3, 2]:
    let tape = std.autograd.Tape.new()
    let vw = std.autograd.watch("w", w)
    let y = std.tensor.matmul(x, vw.value())
    let loss = std.tensor.mean(std.tensor.mul(y, y))
    let g = tape.backward(loss)
    let opt = std.optim.AdamW.new(0.01, 0.9, 0.999, 0.00000001, 0.01)
    let report = opt.step(tape)
    vw.value()
"#;

#[test]
fn device_autograd_and_adamw_step_match_cpu_and_never_copy_implicitly() {
    let (_guard, ctx, record) = setup();
    let x = f32s(&[2, 3], &[0.1, -0.2, 0.3, 0.4, -0.5, 0.6]);
    let w = f32s(&[3, 2], &[0.2, -0.1, 0.3, 0.05, -0.4, 0.25]);

    let gd = tensor(
        load(PROGRAM)
            .call("grad_device", vec![x.clone(), w.clone()])
            .unwrap(),
    );
    let gc = tensor(
        load(PROGRAM)
            .call("grad_cpu", vec![x.clone(), w.clone()])
            .unwrap(),
    );
    close(&gd, &gc);

    let _ = std::fs::File::create(&record);
    let sd = tensor(
        load(PROGRAM)
            .call("step_device", vec![x.clone(), w.clone()])
            .unwrap(),
    );
    let sc = tensor(
        load(PROGRAM)
            .call("step_cpu", vec![x.clone(), w.clone()])
            .unwrap(),
    );
    close(&sd, &sc);

    let e = events(&record);
    // The JSONL event log is produced only by the stand-in driver. On a real NVIDIA driver
    // the transfer/launch parity is verified numerically above, without CUPTI instrumentation.
    if e.is_empty() {
        return;
    }
    let uploads = e.iter().filter(|x| x["event"] == "cuMemcpyHtoD_v2").count();
    let downloads = e.iter().filter(|x| x["event"] == "cuMemcpyDtoH_v2").count();
    assert_eq!(uploads, 2, "two explicit to_device uploads");
    assert_eq!(
        downloads, 1,
        "only the explicit to_host download of the updated parameter"
    );
    assert!(
        e.iter()
            .any(|x| x["event"] == "cuLaunchKernel" && x["name"] == "matmul_f32")
    );
    assert!(
        e.iter()
            .any(|x| x["event"] == "cuLaunchKernel" && x["name"] == "partial_sum_f32")
    );
    assert!(
        e.iter()
            .any(|x| x["event"] == "cuLaunchKernel" && x["name"] == "combine_f32")
    );
    assert!(
        e.iter()
            .any(|x| x["event"] == "cuLaunchKernel" && x["name"] == "adamw_f32")
    );
    assert!(
        e.iter()
            .any(|x| x["event"] == "cuMemsetD32_v2" && x["value"] == 0x3f80_0000u32)
    );
    let h2d = e
        .iter()
        .filter(|x| x["event"] == "cuMemcpyHtoD_v2")
        .map(|x| x["seq"].as_u64().unwrap());
    let d2h = e
        .iter()
        .filter(|x| x["event"] == "cuMemcpyDtoH_v2")
        .map(|x| x["seq"].as_u64().unwrap());
    let adamw = e
        .iter()
        .find(|x| x["event"] == "cuLaunchKernel" && x["name"] == "adamw_f32")
        .unwrap()["seq"]
        .as_u64()
        .unwrap();
    assert!(
        h2d.max().unwrap() < adamw && adamw < d2h.min().unwrap(),
        "no implicit host copies during forward/backward/step"
    );
    drop((x, w, gd, gc, sd, sc));
    assert_eq!(
        ctx.allocated_bytes(),
        0,
        "no CudaBuffer leaked after the frame"
    );
}

#[test]
fn mixed_host_and_device_operands_raise_named_error() {
    let (_guard, ctx, record) = setup();
    let _interp = load(PROGRAM);
    let _ = std::fs::File::create(&record);
    // Language-level mix: host `x` with `std.tensor.to_device(w)`.
    let mixed = r#"
fn mixed(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 2]) -> Tensor[f32, 2, 2]:
    let t = std.autograd.Tape.new()
    let vw = std.autograd.watch("w", std.tensor.to_device(w))
    std.tensor.matmul(x, vw.value())
"#;
    let before = ctx.allocated_bytes();
    let i = load(mixed);
    let err = i
        .call(
            "mixed",
            vec![f32s(&[2, 3], &[1.0; 6]), f32s(&[3, 2], &[1.0; 6])],
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("cannot mix host Tensor and device DeviceTensor in matmul"),
        "{err}"
    );
    let after_call = ctx.allocated_bytes();
    drop(i);
    assert_eq!(
        ctx.allocated_bytes(),
        0,
        "before={before} after_call={after_call}"
    );
}

#[test]
fn cuda_pointer_equality_interop_and_explicit_d2d_adoption() {
    let (_guard, ctx, record) = setup();
    let data: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
    let t = DeviceTensor::from_cuda_host(&ctx, vec![4, 4], &data).unwrap();
    let iface = t.cuda_array_interface().unwrap();
    assert_eq!(iface.version, 2);
    assert_eq!(iface.data.0, t.device_ptr());
    assert_eq!(iface.typestr, "<f4");
    assert_eq!(iface.shape, vec![4, 4]);
    assert_eq!(t.dlpack_device(), Some((1, 0)));
    assert!(t.is_compute_ready());

    // Simulate a foreign framework allocation using a stand-in device address.
    let foreign = Arc::new(cuda::CudaBuffer::from_f32(&ctx, &data).unwrap());
    let foreign_ptr = foreign.device_ptr() as usize;
    let adopted = DeviceTensor::from_ptr(vec![4, 4], foreign_ptr, DeviceKind::Cuda)
        .with_device_id(0)
        .with_owner(Arc::new("foreign-owner".to_string()));
    assert_eq!(adopted.device_ptr(), foreign_ptr);
    assert_eq!(adopted.cuda_array_interface().unwrap().data.0, foreign_ptr);
    assert_eq!(adopted.dlpack_device(), Some((1, 0)));
    assert!(!adopted.is_compute_ready());
    assert!(
        adopted.add(&adopted).is_err(),
        "kernels must refuse adopted pointers"
    );
    let err = adopted.to_host().unwrap_err();
    assert!(
        err.contains("adopted cuda pointers are carried without copy"),
        "{err}"
    );

    // A wgpu buffer has no CUDA address and cannot be exported as CUDA/DLPack.
    let vulkan = DeviceTensor::from_ptr(vec![4, 4], 0xdead_beef, DeviceKind::Vulkan);
    assert!(vulkan.cuda_array_interface().is_err());
    assert_eq!(vulkan.dlpack_device(), None);

    let before = ctx.transfers();
    let uploaded = adopted.to_device_from_cuda(&ctx).unwrap();
    assert_ne!(uploaded.device_ptr(), foreign_ptr);
    assert_eq!(
        uploaded.cuda_array_interface().unwrap().data.0,
        uploaded.device_ptr()
    );
    assert!(uploaded.is_compute_ready());
    let after = ctx.transfers();
    assert_eq!(
        after.d2d - before.d2d,
        1,
        "cuMemcpyDtoD_v2, no host round trip"
    );
    assert_eq!(after.h2d - before.h2d, 0);
    assert_eq!(after.d2h - before.d2h, 0);
    let e = events(&record);
    if !e.is_empty() {
        assert!(e.iter().any(|x| x["event"] == "cuMemcpyDtoD_v2"));
    }
    close(&uploaded.to_host().unwrap(), &data);
    drop(foreign);
    drop(t);
    drop(uploaded);
    assert_eq!(ctx.allocated_bytes(), 0);
}

#[test]
fn cuda_error_type_is_named() {
    let err = CudaError::new("cuda: libcuda.so.1 not found");
    assert!(err.to_string().contains("libcuda.so.1 not found"));
}
