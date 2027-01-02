//! Exact C-ABI table for cuBLASLt (`cublasLt.h`), loaded dynamically and independently of
//! `ort/cuda`. All constants below are taken from the CUDA 12/13 headers.
#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;
use std::path::Path;

use super::driver::{CUstream, CuHandle, CudaError};

pub const CUBLAS_STATUS_SUCCESS: c_int = 0;
pub const CUBLAS_STATUS_NOT_SUPPORTED: c_int = 13;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;

pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_16F: c_int = 74;
pub const CUBLAS_COMPUTE_32F_FAST_16BF: c_int = 75;

pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

// cublasLtMatmulDescAttributes_t
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
pub const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;
pub const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
// cublasLtMatrixLayoutAttribute_t
pub const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: c_int = 5;
pub const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;
// cublasLtMatmulPreferenceAttributes_t
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
// cublasLtEpilogue_t
pub const CUBLASLT_EPILOGUE_DEFAULT: c_uint = 1;
pub const CUBLASLT_EPILOGUE_BIAS: c_uint = 4;
pub const CUBLASLT_EPILOGUE_RELU_BIAS: c_uint = 6;
pub const CUBLASLT_EPILOGUE_GELU_BIAS: c_uint = 36;
/// 32 MiB default workspace, allocated once per CUDA context.
pub const DEFAULT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

pub type cublasLtHandle_t = CuHandle;
pub type cublasLtMatmulDesc_t = CuHandle;
pub type cublasLtMatrixLayout_t = CuHandle;
pub type cublasLtMatmulPreference_t = CuHandle;
pub type CublasLtHandle_t = cublasLtHandle_t;
pub type CublasLtMatmulDesc_t = cublasLtMatmulDesc_t;
pub type CublasLtMatrixLayout_t = cublasLtMatrixLayout_t;
pub type CublasLtMatmulPreference_t = cublasLtMatmulPreference_t;

/// `cublasLtMatmulAlgo_t`: `uint64_t data[8]` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

/// Exact C layout of `cublasLtMatmulHeuristicResult_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: c_int,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

impl Default for CublasLtMatmulHeuristicResult {
    fn default() -> Self {
        Self {
            algo: CublasLtMatmulAlgo::default(),
            workspace_size: 0,
            state: CUBLAS_STATUS_NOT_SUPPORTED,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

/// The complete v1 cuBLASLt symbol table (RFC 0049 section 2).
pub struct BlasApi {
    _lib: libloading::Library,
    pub path: std::path::PathBuf,
    pub cublasLtCreate: unsafe extern "C" fn(*mut cublasLtHandle_t) -> c_int,
    pub cublasLtDestroy: unsafe extern "C" fn(cublasLtHandle_t) -> c_int,
    pub cublasLtGetStatusName: unsafe extern "C" fn(c_int) -> *const c_char,
    pub cublasLtGetStatusString: unsafe extern "C" fn(c_int) -> *const c_char,
    pub cublasLtMatmulDescCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulDesc_t, c_int, c_int) -> c_int,
    pub cublasLtMatmulDescDestroy: unsafe extern "C" fn(cublasLtMatmulDesc_t) -> c_int,
    pub cublasLtMatmulDescSetAttribute:
        unsafe extern "C" fn(cublasLtMatmulDesc_t, c_int, *const c_void, usize) -> c_int,
    pub cublasLtMatrixLayoutCreate:
        unsafe extern "C" fn(*mut cublasLtMatrixLayout_t, c_int, u64, u64, i64) -> c_int,
    pub cublasLtMatrixLayoutDestroy: unsafe extern "C" fn(cublasLtMatrixLayout_t) -> c_int,
    pub cublasLtMatrixLayoutSetAttribute:
        unsafe extern "C" fn(cublasLtMatrixLayout_t, c_int, *const c_void, usize) -> c_int,
    pub cublasLtMatmulPreferenceCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulPreference_t) -> c_int,
    pub cublasLtMatmulPreferenceDestroy: unsafe extern "C" fn(cublasLtMatmulPreference_t) -> c_int,
    pub cublasLtMatmulPreferenceSetAttribute:
        unsafe extern "C" fn(cublasLtMatmulPreference_t, c_int, *const c_void, usize) -> c_int,
    pub cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> c_int,
    pub cublasLtMatmul: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        *const c_void,
        *const c_void,
        cublasLtMatrixLayout_t,
        *const c_void,
        cublasLtMatrixLayout_t,
        *const c_void,
        *const c_void,
        cublasLtMatrixLayout_t,
        *mut c_void,
        cublasLtMatrixLayout_t,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        CUstream,
    ) -> c_int,
}

impl fmt::Debug for BlasApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlasApi({})", self.path.display())
    }
}

fn symbol<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, CudaError> {
    // SAFETY: `lib` is retained by `BlasApi` for the lifetime of the pointer.
    unsafe { lib.get(name) }.map(|s| *s).map_err(|e| {
        CudaError::new(format!(
            "cuda: cuBLASLt symbol {} not found: {e}",
            String::from_utf8_lossy(name)
        ))
    })
}

impl BlasApi {
    pub fn open(path: &Path) -> Result<Self, CudaError> {
        #[cfg(unix)]
        let lib = unsafe { libloading::os::unix::Library::open(Some(path), 0x2) };
        #[cfg(windows)]
        let lib = unsafe { libloading::Library::new(path) };
        #[cfg(not(any(unix, windows)))]
        let lib: Result<libloading::Library, _> = Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no cuBLASLt on this platform",
        ));
        let lib = lib
            .map(libloading::Library::from)
            .map_err(|e| CudaError::new(format!("cuda: cannot load {} ({e})", path.display())))?;
        Ok(Self {
            cublasLtCreate: symbol(&lib, b"cublasLtCreate\0")?,
            cublasLtDestroy: symbol(&lib, b"cublasLtDestroy\0")?,
            cublasLtGetStatusName: symbol(&lib, b"cublasLtGetStatusName\0")?,
            cublasLtGetStatusString: symbol(&lib, b"cublasLtGetStatusString\0")?,
            cublasLtMatmulDescCreate: symbol(&lib, b"cublasLtMatmulDescCreate\0")?,
            cublasLtMatmulDescDestroy: symbol(&lib, b"cublasLtMatmulDescDestroy\0")?,
            cublasLtMatmulDescSetAttribute: symbol(&lib, b"cublasLtMatmulDescSetAttribute\0")?,
            cublasLtMatrixLayoutCreate: symbol(&lib, b"cublasLtMatrixLayoutCreate\0")?,
            cublasLtMatrixLayoutDestroy: symbol(&lib, b"cublasLtMatrixLayoutDestroy\0")?,
            cublasLtMatrixLayoutSetAttribute: symbol(&lib, b"cublasLtMatrixLayoutSetAttribute\0")?,
            cublasLtMatmulPreferenceCreate: symbol(&lib, b"cublasLtMatmulPreferenceCreate\0")?,
            cublasLtMatmulPreferenceDestroy: symbol(&lib, b"cublasLtMatmulPreferenceDestroy\0")?,
            cublasLtMatmulPreferenceSetAttribute: symbol(
                &lib,
                b"cublasLtMatmulPreferenceSetAttribute\0",
            )?,
            cublasLtMatmulAlgoGetHeuristic: symbol(&lib, b"cublasLtMatmulAlgoGetHeuristic\0")?,
            cublasLtMatmul: symbol(&lib, b"cublasLtMatmul\0")?,
            path: path.to_path_buf(),
            _lib: lib,
        })
    }

    pub fn status_name(&self, status: c_int) -> String {
        // SAFETY: the cuBLASLt status name is a static NUL-terminated string.
        let ptr = unsafe { (self.cublasLtGetStatusName)(status) };
        if ptr.is_null() {
            format!("CUBLAS_STATUS_{status}")
        } else {
            // SAFETY: static C string.
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn status_error(&self, status: c_int, op: &str) -> CudaError {
        CudaError::new(format!(
            "cuda: {op} failed with {}",
            self.status_name(status)
        ))
    }
}

/// `libcublasLt.so.13`, `libcublasLt.so.12`, `libcublasLt.so` in that order, with
/// `TELVAX_CUBLASLT_PATH` honoured first.
pub const BLAS_NAMES: &[&str] = &[
    "libcublasLt.so.13",
    "libcublasLt.so.12",
    "libcublasLt.so",
    "cublasLt.dll",
];

pub fn load_blas() -> Result<BlasApi, CudaError> {
    let candidates = super::driver::lookup_candidates("TELVAX_CUBLASLT_PATH", BLAS_NAMES);
    let mut errors = Vec::new();
    for path in &candidates {
        match BlasApi::open(path) {
            Ok(api) => return Ok(api),
            Err(e) => errors.push(format!("{}: {e}", path.display())),
        }
    }
    Err(CudaError::new(format!(
        "cuda: libcublasLt.so.13 / .so.12 not found (tried: {}); install the CUDA runtime or set TELVAX_CUBLASLT_PATH",
        errors.join("; ")
    )))
}
