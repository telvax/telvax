//! Exact C-ABI table for the CUDA Driver API (`cuda.h`), loaded dynamically.
//!
//! No CUDA toolkit, `nvcc`, `cudart` or `CUDA_PATH` is needed at build time. Every symbol is an
//! `extern "C"` function pointer resolved with `libloading` at run time; the library handle lives
//! as long as the table. `_v2` variants are mandatory for 64-bit `CUdeviceptr` and `size_t`.
#![allow(non_snake_case)]

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::fmt;
use std::path::{Path, PathBuf};

// cuda.h constants (RFC 0049 section 2).
pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: c_int = 2;
pub const CUDA_ERROR_NO_DEVICE: c_int = 100;
pub const CUDA_ERROR_INVALID_DEVICE: c_int = 101;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;
pub const CU_JIT_OPTIMIZATION_LEVEL: c_uint = 7;
pub const CU_JIT_TARGET: c_uint = 9;
pub const CU_JIT_FMA: c_uint = 24;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const JIT_ERROR_LOG_BYTES: usize = 4096;
pub const MIN_SM: i32 = 80;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;

/// Opaque pointer-sized driver handles. `repr(transparent)` keeps the exact C ABI.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct CuHandle(pub *mut c_void);

unsafe impl Send for CuHandle {}
unsafe impl Sync for CuHandle {}

pub type CUcontext = CuHandle;
pub type CUmodule = CuHandle;
pub type CUfunction = CuHandle;
pub type CUstream = CuHandle;

/// `cuGetErrorName` / `cuGetErrorString` signatures.
pub type GetErrorName = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;
pub type GetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

/// A named, diagnostic error from the CUDA launcher. Never falls back to CPU or Vulkan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    pub message: String,
    pub code: Option<c_int>,
}

impl CudaError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
        }
    }

    pub fn from_result(code: CUresult, api: &str, api_table: &DriverApi) -> Self {
        let name = api_table.error_name(code);
        let detail = api_table.error_string(code);
        let text = match (name, detail) {
            (Some(n), Some(d)) if n != d => format!("{n} ({code}): {d}"),
            (Some(n), _) => format!("{n} ({code})"),
            (None, Some(d)) => format!("CUresult {code}: {d}"),
            (None, None) => format!("CUresult {code}"),
        };
        Self {
            message: format!("cuda: {api} failed with {text}"),
            code: Some(code),
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CudaError {}

/// A single dynamic symbol lookup failure.
fn symbol<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, CudaError> {
    // SAFETY: the library is kept alive in `DriverApi` for the lifetime of the function pointer.
    unsafe { lib.get(name) }.map(|s| *s).map_err(|e| {
        CudaError::new(format!(
            "cuda: symbol {} not found: {e}",
            String::from_utf8_lossy(name)
        ))
    })
}

/// The complete v1 CUDA Driver API symbol table (`cuda.h`, RFC 0049 section 2).
pub struct DriverApi {
    _lib: libloading::Library,
    pub path: PathBuf,
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceComputeCapability:
        unsafe extern "C" fn(*mut c_int, *mut c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cuCtxGetCurrent: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxPushCurrent_v2: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub cuCtxPopCurrent_v2: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *const c_uint,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyDtoD_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    pub cuMemsetD32_v2: unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuGetErrorName: GetErrorName,
    pub cuGetErrorString: GetErrorString,
}

impl fmt::Debug for DriverApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DriverApi({})", self.path.display())
    }
}

impl DriverApi {
    /// Loads the driver library at `path` with `RTLD_NOW | RTLD_LOCAL` and resolves every symbol.
    pub fn open(path: &Path) -> Result<Self, CudaError> {
        #[cfg(unix)]
        let lib = {
            // SAFETY: `RTLD_NOW` = 0x2, `RTLD_LOCAL` = 0 on Linux; the filename is a caller path.
            unsafe { libloading::os::unix::Library::open(Some(path), 0x2) }
        };
        #[cfg(windows)]
        let lib = {
            // SAFETY: `LoadLibraryA` via libloading::Library::new on Windows.
            unsafe { libloading::Library::new(path) }
        };
        #[cfg(not(any(unix, windows)))]
        let lib: Result<libloading::Library, _> = Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no CUDA driver on this platform",
        ));
        let lib = lib.map(libloading::Library::from).map_err(|e| {
            CudaError::new(format!(
                "cuda: cannot load {} ({e}); install the NVIDIA driver and run `telvax doctor`",
                path.display()
            ))
        })?;
        Ok(Self {
            cuInit: symbol(&lib, b"cuInit\0")?,
            cuDeviceGetCount: symbol(&lib, b"cuDeviceGetCount\0")?,
            cuDeviceGet: symbol(&lib, b"cuDeviceGet\0")?,
            cuDeviceGetName: symbol(&lib, b"cuDeviceGetName\0")?,
            cuDeviceComputeCapability: symbol(&lib, b"cuDeviceComputeCapability\0")?,
            cuDeviceGetAttribute: symbol(&lib, b"cuDeviceGetAttribute\0")?,
            cuCtxCreate_v2: symbol(&lib, b"cuCtxCreate_v2\0")?,
            cuCtxGetCurrent: symbol(&lib, b"cuCtxGetCurrent\0")?,
            cuCtxSetCurrent: symbol(&lib, b"cuCtxSetCurrent\0")?,
            cuCtxPushCurrent_v2: symbol(&lib, b"cuCtxPushCurrent_v2\0")?,
            cuCtxPopCurrent_v2: symbol(&lib, b"cuCtxPopCurrent_v2\0")?,
            cuCtxDestroy_v2: symbol(&lib, b"cuCtxDestroy_v2\0")?,
            cuModuleLoadData: symbol(&lib, b"cuModuleLoadData\0")?,
            cuModuleLoadDataEx: symbol(&lib, b"cuModuleLoadDataEx\0")?,
            cuModuleGetFunction: symbol(&lib, b"cuModuleGetFunction\0")?,
            cuModuleUnload: symbol(&lib, b"cuModuleUnload\0")?,
            cuStreamCreate: symbol(&lib, b"cuStreamCreate\0")?,
            cuStreamSynchronize: symbol(&lib, b"cuStreamSynchronize\0")?,
            cuStreamDestroy_v2: symbol(&lib, b"cuStreamDestroy_v2\0")?,
            cuMemAlloc_v2: symbol(&lib, b"cuMemAlloc_v2\0")?,
            cuMemFree_v2: symbol(&lib, b"cuMemFree_v2\0")?,
            cuMemcpyHtoD_v2: symbol(&lib, b"cuMemcpyHtoD_v2\0")?,
            cuMemcpyDtoH_v2: symbol(&lib, b"cuMemcpyDtoH_v2\0")?,
            cuMemcpyDtoD_v2: symbol(&lib, b"cuMemcpyDtoD_v2\0")?,
            cuMemsetD32_v2: symbol(&lib, b"cuMemsetD32_v2\0")?,
            cuLaunchKernel: symbol(&lib, b"cuLaunchKernel\0")?,
            cuGetErrorName: symbol(&lib, b"cuGetErrorName\0")?,
            cuGetErrorString: symbol(&lib, b"cuGetErrorString\0")?,
            path: path.to_path_buf(),
            _lib: lib,
        })
    }

    pub fn error_name(&self, code: CUresult) -> Option<String> {
        self.error_text(self.cuGetErrorName, code)
    }

    pub fn error_string(&self, code: CUresult) -> Option<String> {
        self.error_text(self.cuGetErrorString, code)
    }

    fn error_text(&self, f: GetErrorName, code: CUresult) -> Option<String> {
        let mut ptr: *const c_char = std::ptr::null();
        // SAFETY: `f` is a valid cuGetErrorName/String from the loaded driver.
        let rc = unsafe { f(code, &mut ptr) };
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return None;
        }
        // SAFETY: the driver returns a NUL-terminated static string.
        Some(
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

/// Candidate library names in the exact documented lookup order.
pub const DRIVER_NAMES: &[&str] = &["libcuda.so.1", "libcuda.so", "nvcuda.dll"];

/// Expand an env override (explicit file or directory) plus the system search names.
pub fn lookup_candidates(env: &str, names: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(val) = std::env::var(env)
        && !val.trim().is_empty()
    {
        let p = PathBuf::from(val.trim());
        if p.is_dir() {
            for n in names {
                out.push(p.join(n));
            }
        } else {
            out.push(p);
        }
    }
    for n in names {
        out.push(PathBuf::from(n));
    }
    out
}

/// Attempts to open the driver honouring `TELVAX_CUDA_PATH`, with a named error listing every path.
pub fn load_driver() -> Result<DriverApi, CudaError> {
    let candidates = lookup_candidates("TELVAX_CUDA_PATH", DRIVER_NAMES);
    let mut errors = Vec::new();
    for path in &candidates {
        match DriverApi::open(path) {
            Ok(api) => return Ok(api),
            Err(e) => errors.push(format!("{}: {e}", path.display())),
        }
    }
    Err(CudaError::new(format!(
        "cuda: libcuda.so.1 not found (tried: {}); install the NVIDIA driver and run `telvax doctor`",
        errors.join("; ")
    )))
}

/// Platform check before attempting any dlopen.
pub fn platform_error() -> Option<CudaError> {
    if cfg!(any(target_os = "linux", target_os = "windows")) {
        None
    } else {
        Some(CudaError::new(
            "cuda: no NVIDIA driver on this platform (UnsupportedPlatform); wgpu/Metal remains the GPU path",
        ))
    }
}
