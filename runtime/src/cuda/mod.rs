//! Dynamic CUDA Driver API and cuBLASLt launcher (RFC 0049, #621).
//!
//! Feature-gated by `cuda = ["dep:libloading"]`, independent of `ort/cuda`. No CUDA toolkit is
//! required to compile; missing driver, capability or cuBLASLt always yields a named error, never
//! a silent CPU or Vulkan fallback.

pub mod autograd;
pub mod blas;
pub mod context;
pub mod driver;
pub mod gemm;
pub mod launch;

use std::sync::{Arc, OnceLock};

pub use context::{CudaBuffer, CudaContext, CudaDType, GemmEpilogue, MatmulMode, TransferCounts};
pub use driver::{CudaError, DriverApi};

static CUDA_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records that an `Interp` selected `Device::Cuda`, so `to_device` routes to CUDA.
pub fn mark_requested() {
    CUDA_REQUESTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

static DRIVER: OnceLock<Result<DriverApi, CudaError>> = OnceLock::new();
static CONTEXT: OnceLock<Result<Arc<CudaContext>, CudaError>> = OnceLock::new();

fn driver_once() -> &'static Result<DriverApi, CudaError> {
    DRIVER.get_or_init(|| {
        if let Some(e) = driver::platform_error() {
            return Err(e);
        }
        driver::load_driver()
    })
}

/// Loads (once per process) the CUDA driver honouring `TELVAX_CUDA_PATH`.
pub fn load() -> Result<&'static DriverApi, CudaError> {
    driver_once().as_ref().map_err(|e| e.clone())
}

/// Process-wide CUDA context, initialised on the first launcher call.
///
/// Honours `TELVAX_DEVICE`, `TELVAX_CUDA_ORDINAL` and `TELVAX_CUDA_MATMUL`.
pub fn global() -> Result<Arc<CudaContext>, CudaError> {
    CONTEXT
        .get_or_init(|| {
            let api = load()?;
            let ordinal = std::env::var("TELVAX_CUDA_ORDINAL")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            CudaContext::init(api, ordinal, MatmulMode::from_env()).map(Arc::new)
        })
        .clone()
        .map_err(|e| e.clone())
}

/// Non-fatal capability snapshot for `telvax doctor` and diagnostics tests.
#[derive(Debug, Clone)]
pub struct CudaProbe {
    pub driver: bool,
    pub driver_path: Option<String>,
    pub device_name: Option<String>,
    pub sm: Option<u32>,
    pub blas: bool,
    pub blas_path: Option<String>,
    pub error: Option<String>,
    pub matmul_mode: MatmulMode,
}

/// Probes driver, device capability and cuBLASLt without creating a process-wide context.
pub fn probe() -> CudaProbe {
    let mut out = CudaProbe {
        driver: false,
        driver_path: None,
        device_name: None,
        sm: None,
        blas: false,
        blas_path: None,
        error: None,
        matmul_mode: MatmulMode::from_env(),
    };
    let api = match load() {
        Ok(a) => a,
        Err(e) => {
            out.error = Some(e.message);
            return out;
        }
    };
    out.driver = true;
    out.driver_path = Some(api.path.display().to_string());
    // Use a fresh context so probing does not mutate the global stream or module cache.
    let ctx = match CudaContext::init(api, 0, out.matmul_mode) {
        Ok(c) => c,
        Err(e) => {
            out.error = Some(e.message);
            return out;
        }
    };
    out.device_name = Some(ctx.name.clone());
    out.sm = Some(ctx.sm());
    if let Ok(blas) = blas::load_blas() {
        out.blas = true;
        out.blas_path = Some(blas.path.display().to_string());
    }
    out
}

/// The three `telvax doctor` lines specified in RFC 0049 section 1.
pub fn doctor_lines() -> Vec<String> {
    let p = probe();
    let driver_line = match (&p.device_name, p.sm) {
        (Some(name), Some(sm)) => format!("yes ({name}, sm_{sm:02})"),
        _ => "no".to_string(),
    };
    let blas_line = match &p.blas_path {
        Some(path) => format!("yes ({path})"),
        None => "no".to_string(),
    };
    vec![
        format!(
            "CUDA (--device cuda)     {}",
            if p.driver { "yes" } else { "no" }
        ),
        format!("CUDA driver:             {}", driver_line),
        format!("cuBLASLt:                {}", blas_line),
        format!("CUDA matmul mode:        {}", p.matmul_mode.as_str()),
    ]
}

/// Whether `--device cuda` / `TELVAX_DEVICE=cuda` is requested.
pub fn requested() -> bool {
    CUDA_REQUESTED.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var("TELVAX_DEVICE").is_ok_and(|v| v.eq_ignore_ascii_case("cuda"))
}
