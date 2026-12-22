//! Named diagnostics when the CUDA driver, compute capability, cuBLASLt or JIT is missing
//! (RFC 0049 section 7). One test function so failure-injection env vars never race.
#![cfg(feature = "cuda")]

fn set_var(k: &str, v: impl AsRef<std::ffi::OsStr>) {
    unsafe { std::env::set_var(k, v) }
}
fn remove_var(k: &str) {
    unsafe { std::env::remove_var(k) }
}

use std::path::PathBuf;
use std::sync::Arc;

use telvax_runtime::cuda::blas::load_blas;
use telvax_runtime::cuda::driver::{self, DriverApi};
use telvax_runtime::cuda::gemm;
use telvax_runtime::cuda::{CudaBuffer, CudaContext, CudaDType, MatmulMode, doctor_lines, probe};

fn target_debug() -> PathBuf {
    PathBuf::from(std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| "../target".into()))
        .join("debug")
}

fn driver() -> &'static DriverApi {
    Box::leak(Box::new(
        DriverApi::open(&target_debug().join("libtelvax_fake_cuda.so")).unwrap(),
    ))
}

#[test]
fn named_errors_for_absent_driver_capability_oom_jit_and_cublaslt() {
    let dir = target_debug();
    let good_driver = dir.join("libtelvax_fake_cuda.so");
    let good_blas = dir.join("libtelvax_fake_cublasLt.so");
    let record = dir.join("telvax_fake_cuda_diagnostics.jsonl");
    set_var("TELVAX_FAKE_CUDA_RECORD", &record);
    let _ = std::fs::remove_file(&record);
    let run_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    if std::env::var("TELVAX_FAKE_CUDA_RUN_ID").is_err() {
        set_var("TELVAX_FAKE_CUDA_RUN_ID", run_id.to_string());
    }

    // 1. Driver absent: named error and `telvax doctor` reports "no".
    set_var("TELVAX_CUDA_PATH", dir.join("libtelvax_does_not_exist.so"));
    let err = driver::load_driver().unwrap_err();
    assert!(
        err.message.contains("cuda: libcuda.so.1 not found"),
        "{err}"
    );
    let p = probe();
    assert!(!p.driver);
    let lines = doctor_lines();
    assert!(lines[0].contains("no"), "{lines:?}");
    assert!(
        lines[1].contains("CUDA driver:             no"),
        "{lines:?}"
    );
    assert!(
        lines[2].contains("cuBLASLt:                no"),
        "{lines:?}"
    );

    // 2. cuInit returns CUDA_ERROR_NO_DEVICE (100).
    set_var("TELVAX_CUDA_PATH", &good_driver);
    set_var("TELVAX_FAKE_CUDA_INIT_RESULT", "100");
    let err = CudaContext::init(driver(), 0, MatmulMode::Deterministic).unwrap_err();
    assert_eq!(
        err.message,
        "cuda: cuInit returned CUDA_ERROR_NO_DEVICE (100) for device 0; no NVIDIA GPU is available"
    );
    remove_var("TELVAX_FAKE_CUDA_INIT_RESULT");

    // 3. Compute capability sm_75 < sm_80.
    set_var("TELVAX_FAKE_CUDA_CAP", "7,5");
    let err = CudaContext::init(driver(), 0, MatmulMode::Deterministic).unwrap_err();
    assert!(err.message.contains("compute capability sm_75"), "{err}");
    assert!(err.message.contains("sm_80 or newer"), "{err}");
    set_var("TELVAX_FAKE_CUDA_CAP", "12,0");

    // 4. cuMemAlloc_v2 OOM reports requested bytes and device ordinal.
    let ctx = Arc::new(CudaContext::init(driver(), 0, MatmulMode::Deterministic).unwrap());
    set_var("TELVAX_FAKE_CUDA_ALLOC_FAIL", "1");
    let err = CudaBuffer::alloc_zeroed(&ctx, 123_456_789).unwrap_err();
    assert!(
        err.message
            .contains("cuMemAlloc_v2(123456789 bytes) failed"),
        "{err}"
    );
    assert!(err.message.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{err}");
    assert!(err.message.contains("on device 0"), "{err}");
    remove_var("TELVAX_FAKE_CUDA_ALLOC_FAIL");

    // 5. JIT error log is propagated verbatim.
    set_var(
        "TELVAX_FAKE_CUDA_JIT_LOG",
        "error: unknown instruction 'bogus'",
    );
    let a = CudaBuffer::alloc_zeroed(&ctx, 16).unwrap();
    let b = CudaBuffer::alloc_zeroed(&ctx, 16).unwrap();
    let o = CudaBuffer::alloc_zeroed(&ctx, 16).unwrap();
    let err = gemm::elementwise(&ctx, "add", CudaDType::F32, &a, Some(&b), &o, 4, 0.0).unwrap_err();
    assert!(
        err.message.contains("cuModuleLoadDataEx failed for sm_120"),
        "{err}"
    );
    assert!(
        err.message.contains("error: unknown instruction 'bogus'"),
        "{err}"
    );
    remove_var("TELVAX_FAKE_CUDA_JIT_LOG");
    drop((a, b, o));

    // 6. cuBLASLt absent: named error in `cublaslt` mode; `deterministic` still launches PTX.
    set_var(
        "TELVAX_CUBLASLT_PATH",
        dir.join("libtelvax_fake_blas_missing.so"),
    );
    let err = load_blas().unwrap_err();
    assert!(
        err.message.contains("libcublasLt.so.13 / .so.12 not found"),
        "{err}"
    );
    let blas_ctx = Arc::new(CudaContext::init(driver(), 0, MatmulMode::CublasLt).unwrap());
    let a = CudaBuffer::alloc_zeroed(&blas_ctx, 16).unwrap();
    let b = CudaBuffer::alloc_zeroed(&blas_ctx, 16).unwrap();
    let o = CudaBuffer::alloc_zeroed(&blas_ctx, 16).unwrap();
    let err = gemm::matmul(&blas_ctx, CudaDType::F32, &a, &b, &o, 2, 2, 2).unwrap_err();
    assert!(
        err.message.contains("libcublasLt.so.13 / .so.12 not found"),
        "{err}"
    );
    gemm::matmul(&ctx, CudaDType::F32, &a, &b, &o, 2, 2, 2).unwrap();
    assert_eq!(
        ctx.transfers().launches,
        1,
        "deterministic mode launched PTX"
    );
    drop((a, b, o));

    // 7. cuBLASLt NOT_SUPPORTED status names the failing call.
    set_var("TELVAX_CUBLASLT_PATH", &good_blas);
    set_var("TELVAX_FAKE_CUBLASLT_FAIL", "13");
    let fail_ctx = Arc::new(CudaContext::init(driver(), 0, MatmulMode::CublasLt).unwrap());
    let a = CudaBuffer::alloc_zeroed(&fail_ctx, 16).unwrap();
    let b = CudaBuffer::alloc_zeroed(&fail_ctx, 16).unwrap();
    let o = CudaBuffer::alloc_zeroed(&fail_ctx, 16).unwrap();
    let err = gemm::matmul(&fail_ctx, CudaDType::F32, &a, &b, &o, 2, 2, 2).unwrap_err();
    assert!(err.message.contains("CUBLAS_STATUS_NOT_SUPPORTED"), "{err}");
    remove_var("TELVAX_FAKE_CUBLASLT_FAIL");
    drop((a, b, o));
}
