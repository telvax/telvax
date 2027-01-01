//! CUDA context, stream, device buffers and transfer accounting (RFC 0049 sections 2, 5).

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::blas::{
    BlasApi, CUBLAS_STATUS_SUCCESS, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
    CublasLtMatmulHeuristicResult, CublasLtMatmulPreference_t, DEFAULT_WORKSPACE_BYTES,
};
use super::driver::{
    CU_STREAM_NON_BLOCKING, CUDA_ERROR_NO_DEVICE, CUDA_SUCCESS, CUcontext, CUdevice, CUdeviceptr,
    CUstream, CudaError, DriverApi,
};
use super::launch::ModuleCache;

/// Which GEMM path a CUDA context uses, explicitly declared (no implicit switching).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MatmulMode {
    /// Emitted PTX `matmul_*` kernels with pairwise-128 K accumulation (RFC 0050 bit identity).
    #[default]
    Deterministic,
    /// cuBLASLt with FP32 accumulation and a fixed cached heuristic algo.
    CublasLt,
}

impl MatmulMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "ptx",
            Self::CublasLt => "cublaslt",
        }
    }

    pub fn from_env() -> Self {
        match std::env::var("TELVAX_CUDA_MATMUL").as_deref() {
            Ok("cublaslt") => Self::CublasLt,
            _ => Self::Deterministic,
        }
    }
}

/// Snapshot of host/device transfers and kernel launches recorded by a context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransferCounts {
    pub h2d: u64,
    pub d2h: u64,
    pub d2d: u64,
    pub memset: u64,
    pub launches: u64,
    pub syncs: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Counters {
    pub h2d: AtomicUsize,
    pub d2h: AtomicUsize,
    pub d2d: AtomicUsize,
    pub memset: AtomicUsize,
    pub launches: AtomicUsize,
    pub syncs: AtomicUsize,
}

/// A device-resident buffer owned by Telvax. The last `Arc` drop calls `cuMemFree_v2`.
#[derive(Debug)]
pub struct CudaBuffer {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
    pub device_id: i32,
    pub ctx: Arc<CudaContext>,
}

impl CudaBuffer {
    /// `cuMemAlloc_v2` (256-byte aligned) with a named OOM error including requested bytes.
    pub fn alloc(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self, CudaError> {
        let bytes = bytes.max(1);
        let mut ptr: CUdeviceptr = 0;
        let api = ctx.driver();
        let rc = ctx.with_current(|| unsafe { (api.cuMemAlloc_v2)(&mut ptr, bytes) })?;
        if rc != CUDA_SUCCESS {
            let name = api
                .error_name(rc)
                .unwrap_or_else(|| format!("CUresult {rc}"));
            return Err(CudaError::new(format!(
                "cuda: cuMemAlloc_v2({bytes} bytes) failed with {name} ({rc}) on device {}",
                ctx.ordinal
            )));
        }
        ctx.allocated_bytes.fetch_add(bytes, Ordering::Relaxed);
        Ok(Self {
            ptr,
            bytes,
            device_id: ctx.ordinal,
            ctx: ctx.clone(),
        })
    }

    pub fn alloc_zeroed(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self, CudaError> {
        let buf = Self::alloc(ctx, bytes)?;
        buf.memset_u32(0)?;
        Ok(buf)
    }

    pub fn from_f32(ctx: &Arc<CudaContext>, data: &[f32]) -> Result<Self, CudaError> {
        let buf = Self::alloc(ctx, std::mem::size_of_val(data))?;
        if !data.is_empty() {
            buf.upload_f32(data)?;
        }
        Ok(buf)
    }

    /// Explicit host-to-device copy (`cuMemcpyHtoD_v2`).
    pub fn upload_f32(&self, data: &[f32]) -> Result<(), CudaError> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err(CudaError::new(format!(
                "cuda: cuMemcpyHtoD_v2 needs {bytes} bytes, buffer has {}",
                self.bytes
            )));
        }
        let api = self.ctx.driver();
        let rc = self.ctx.with_current(|| unsafe {
            (api.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr().cast(), bytes)
        })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuMemcpyHtoD_v2", api));
        }
        self.ctx.counters.h2d.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Explicit host-to-device copy of raw bytes (used for `f16`/`bf16` buffers).
    pub fn upload_bytes(&self, data: &[u8]) -> Result<(), CudaError> {
        if data.len() > self.bytes {
            return Err(CudaError::new(format!(
                "cuda: cuMemcpyHtoD_v2 needs {} bytes, buffer has {}",
                data.len(),
                self.bytes
            )));
        }
        let api = self.ctx.driver();
        let rc = self.ctx.with_current(|| unsafe {
            (api.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr().cast(), data.len())
        })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuMemcpyHtoD_v2", api));
        }
        self.ctx.counters.h2d.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Explicit device-to-host copy of raw bytes.
    pub fn download_bytes(&self, out: &mut [u8]) -> Result<(), CudaError> {
        if out.len() > self.bytes {
            return Err(CudaError::new(format!(
                "cuda: cuMemcpyDtoH_v2 needs {} bytes, buffer has {}",
                out.len(),
                self.bytes
            )));
        }
        self.ctx.synchronize()?;
        let api = self.ctx.driver();
        let rc = self.ctx.with_current(|| unsafe {
            (api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), self.ptr, out.len())
        })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuMemcpyDtoH_v2", api));
        }
        self.ctx.counters.d2h.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Explicit device-to-host copy (`cuStreamSynchronize` then `cuMemcpyDtoH_v2`).
    pub fn download_f32(&self, out: &mut [f32]) -> Result<(), CudaError> {
        let bytes = std::mem::size_of_val(out);
        if bytes > self.bytes {
            return Err(CudaError::new(format!(
                "cuda: cuMemcpyDtoH_v2 needs {bytes} bytes, buffer has {}",
                self.bytes
            )));
        }
        self.ctx.synchronize()?;
        let api = self.ctx.driver();
        let rc = self.ctx.with_current(|| unsafe {
            (api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), self.ptr, bytes)
        })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuMemcpyDtoH_v2", api));
        }
        self.ctx.counters.d2h.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Device-to-device copy (`cuMemcpyDtoD_v2`), used when adopting a foreign pointer on the
    /// same device/context without a host round trip.
    pub fn copy_from_device(&self, src: CUdeviceptr, bytes: usize) -> Result<(), CudaError> {
        if bytes > self.bytes {
            return Err(CudaError::new(format!(
                "cuda: cuMemcpyDtoD_v2 needs {bytes} bytes, buffer has {}",
                self.bytes
            )));
        }
        self.ctx.synchronize()?;
        let api = self.ctx.driver();
        let rc = self
            .ctx
            .with_current(|| unsafe { (api.cuMemcpyDtoD_v2)(self.ptr, src, bytes) })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuMemcpyDtoD_v2", api));
        }
        self.ctx.counters.d2d.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn memset_u32(&self, ui: u32) -> Result<(), CudaError> {
        let words = self.bytes / 4;
        let api = self.ctx.driver();
        let rc = self
            .ctx
            .with_current(|| unsafe { (api.cuMemsetD32_v2)(self.ptr, ui, words) })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuMemsetD32_v2", api));
        }
        self.ctx.counters.memset.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Fills an f32 buffer with `1.0` (`0x3f800000`) without a host transfer.
    pub fn fill_one_f32(&self) -> Result<(), CudaError> {
        self.memset_u32(0x3f80_0000)
    }

    pub fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn len_f32(&self) -> usize {
        self.bytes / 4
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        let api = self.ctx.driver();
        // A buffer might still be in flight on our non-blocking stream.
        let _ = self
            .ctx
            .with_current(|| unsafe { (api.cuStreamSynchronize)(self.ctx.stream) });
        self.ctx.counters.syncs.fetch_add(1, Ordering::Relaxed);
        let rc = self
            .ctx
            .with_current(|| unsafe { (api.cuMemFree_v2)(self.ptr) });
        if rc.is_ok() {
            self.ctx
                .allocated_bytes
                .fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GemmKey {
    pub sm: u32,
    pub dtype: c_int,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub batch: i32,
    pub epilogue: u32,
}

/// A process-wide CUDA context on one device ordinal.
#[derive(Debug)]
pub struct CudaContext {
    pub driver: &'static DriverApi,
    pub ordinal: i32,
    pub device: CUdevice,
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub ctx: CUcontext,
    pub stream: CUstream,
    pub matmul_mode: MatmulMode,
    pub module_cache: Mutex<ModuleCache>,
    blas: OnceLock<Result<&'static BlasApi, CudaError>>,
    blas_handle: Mutex<Option<super::blas::cublasLtHandle_t>>,
    workspace: Mutex<Option<Arc<CudaBuffer>>>,
    heuristics: Mutex<HashMap<GemmKey, CublasLtMatmulHeuristicResult>>,
    allocated_bytes: AtomicUsize,
    pub(crate) counters: Counters,
}

impl CudaContext {
    /// `cuInit(0)`, device selection, compute capability check, context and stream creation.
    pub fn init(
        driver: &'static DriverApi,
        ordinal: i32,
        mode: MatmulMode,
    ) -> Result<Self, CudaError> {
        let rc = unsafe { (driver.cuInit)(0) };
        if rc != CUDA_SUCCESS {
            if rc == CUDA_ERROR_NO_DEVICE {
                return Err(CudaError::new(format!(
                    "cuda: cuInit returned CUDA_ERROR_NO_DEVICE (100) for device {ordinal}; no NVIDIA GPU is available"
                )));
            }
            return Err(CudaError::from_result(rc, "cuInit", driver));
        }
        let mut count: c_int = 0;
        let rc = unsafe { (driver.cuDeviceGetCount)(&mut count) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuDeviceGetCount", driver));
        }
        if ordinal < 0 || ordinal >= count {
            return Err(CudaError::new(format!(
                "cuda: device ordinal {ordinal} is out of range ({count} CUDA device(s) found)"
            )));
        }
        let mut device: CUdevice = 0;
        let rc = unsafe { (driver.cuDeviceGet)(&mut device, ordinal) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuDeviceGet", driver));
        }
        let mut name_buf = [0 as c_char; 256];
        let rc = unsafe { (driver.cuDeviceGetName)(name_buf.as_mut_ptr(), 256, device) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuDeviceGetName", driver));
        }
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        let rc = unsafe { (driver.cuDeviceComputeCapability)(&mut major, &mut minor, device) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(
                rc,
                "cuDeviceComputeCapability",
                driver,
            ));
        }
        let sm = major * 10 + minor;
        if sm < super::driver::MIN_SM {
            return Err(CudaError::new(format!(
                "cuda: device {ordinal} has compute capability sm_{sm:02}; Telvax CUDA kernels require sm_80 or newer"
            )));
        }
        let mut ctx: CUcontext = CUcontext::default();
        let rc = unsafe { (driver.cuCtxCreate_v2)(&mut ctx, 0, device) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuCtxCreate_v2", driver));
        }
        let mut stream: CUstream = CUstream::default();
        let rc = unsafe { (driver.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) };
        if rc != CUDA_SUCCESS {
            unsafe { (driver.cuCtxDestroy_v2)(ctx) };
            return Err(CudaError::from_result(rc, "cuStreamCreate", driver));
        }
        Ok(Self {
            driver,
            ordinal,
            device,
            name,
            major,
            minor,
            ctx,
            stream,
            matmul_mode: mode,
            module_cache: Mutex::new(ModuleCache::default()),
            blas: OnceLock::new(),
            blas_handle: Mutex::new(None),
            workspace: Mutex::new(None),
            heuristics: Mutex::new(HashMap::new()),
            allocated_bytes: AtomicUsize::new(0),
            counters: Counters::default(),
        })
    }

    pub fn driver(&self) -> &'static DriverApi {
        self.driver
    }

    pub fn sm(&self) -> u32 {
        (self.major * 10 + self.minor) as u32
    }

    pub fn matmul_mode(&self) -> MatmulMode {
        self.matmul_mode
    }

    pub fn set_matmul_mode(&mut self, mode: MatmulMode) {
        self.matmul_mode = mode;
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    pub fn transfers(&self) -> TransferCounts {
        TransferCounts {
            h2d: self.counters.h2d.load(Ordering::Relaxed) as u64,
            d2h: self.counters.d2h.load(Ordering::Relaxed) as u64,
            d2d: self.counters.d2d.load(Ordering::Relaxed) as u64,
            memset: self.counters.memset.load(Ordering::Relaxed) as u64,
            launches: self.counters.launches.load(Ordering::Relaxed) as u64,
            syncs: self.counters.syncs.load(Ordering::Relaxed) as u64,
        }
    }

    pub(crate) fn record_launch(&self) {
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
    }

    /// Sets the process-wide current context.
    pub fn set_current(&self) -> Result<(), CudaError> {
        let rc = unsafe { (self.driver.cuCtxSetCurrent)(self.ctx) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuCtxSetCurrent", self.driver));
        }
        Ok(())
    }

    /// Sets the process-wide current context before every driver call, then runs `f`.
    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T, CudaError> {
        let rc = unsafe { (self.driver.cuCtxSetCurrent)(self.ctx) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuCtxSetCurrent", self.driver));
        }
        Ok(f())
    }

    /// Brackets foreign-library calls (cuBLASLt) with `cuCtxPushCurrent_v2`/`cuCtxPopCurrent_v2`.
    pub fn push_current(&self) -> Result<(), CudaError> {
        let mut ctx = self.ctx;
        let rc = unsafe { (self.driver.cuCtxPushCurrent_v2)(&mut ctx) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(
                rc,
                "cuCtxPushCurrent_v2",
                self.driver,
            ));
        }
        Ok(())
    }

    pub fn pop_current(&self) -> Result<(), CudaError> {
        let mut ctx = CUcontext::default();
        let rc = unsafe { (self.driver.cuCtxPopCurrent_v2)(&mut ctx) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(
                rc,
                "cuCtxPopCurrent_v2",
                self.driver,
            ));
        }
        Ok(())
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        let rc = self.with_current(|| unsafe { (self.driver.cuStreamSynchronize)(self.stream) })?;
        self.counters.syncs.fetch_add(1, Ordering::Relaxed);
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(
                rc,
                "cuStreamSynchronize",
                self.driver,
            ));
        }
        Ok(())
    }

    /// Lazily loads `libcublasLt.so*` on the first GEMM.
    pub fn blas(&self) -> Result<&'static BlasApi, CudaError> {
        self.blas
            .get_or_init(|| match super::blas::load_blas() {
                Ok(api) => Ok(Box::leak(Box::new(api))),
                Err(e) => Err(e),
            })
            .clone()
    }

    /// `cublasLtCreate` once per context.
    pub fn blas_handle(&self) -> Result<super::blas::cublasLtHandle_t, CudaError> {
        if let Some(h) = *self.blas_handle.lock().unwrap_or_else(|e| e.into_inner()) {
            return Ok(h);
        }
        let api = self.blas()?;
        let mut handle = super::blas::cublasLtHandle_t::default();
        let status = unsafe { (api.cublasLtCreate)(&mut handle) };
        if status != CUBLAS_STATUS_SUCCESS || handle.0.is_null() {
            return Err(api.status_error(status, "cublasLtCreate"));
        }
        *self.blas_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        Ok(handle)
    }

    /// One 32 MiB workspace per context, allocated with `cuMemAlloc_v2`.
    pub fn workspace(self: &Arc<Self>) -> Result<(CUdeviceptr, usize), CudaError> {
        let mut slot = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        let buf = match &*slot {
            Some(buf) => buf.clone(),
            None => {
                let buf = Arc::new(CudaBuffer::alloc_zeroed(self, DEFAULT_WORKSPACE_BYTES)?);
                *slot = Some(buf.clone());
                buf
            }
        };
        Ok((buf.ptr, buf.bytes))
    }

    pub(crate) fn heuristic(&self, key: GemmKey) -> Option<CublasLtMatmulHeuristicResult> {
        self.heuristics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .copied()
    }

    pub(crate) fn cache_heuristic(&self, key: GemmKey, result: CublasLtMatmulHeuristicResult) {
        self.heuristics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, result);
    }

    /// Creates the cuBLASLt heuristic preference (`MAX_WORKSPACE_BYTES`).
    pub(crate) fn preference(
        &self,
        api: &'static BlasApi,
    ) -> Result<CublasLtMatmulPreference_t, CudaError> {
        let mut pref = CublasLtMatmulPreference_t::default();
        let status = unsafe { (api.cublasLtMatmulPreferenceCreate)(&mut pref) };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(status, "cublasLtMatmulPreferenceCreate"));
        }
        let max_ws: usize = DEFAULT_WORKSPACE_BYTES;
        let status = unsafe {
            (api.cublasLtMatmulPreferenceSetAttribute)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&max_ws as *const usize).cast(),
                std::mem::size_of::<usize>(),
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            unsafe { (api.cublasLtMatmulPreferenceDestroy)(pref) };
            return Err(api.status_error(status, "cublasLtMatmulPreferenceSetAttribute"));
        }
        Ok(pref)
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        let api = self.driver;
        // Dropping the last Arc<CudaBuffer> calls cuMemFree_v2 on this context.
        self.workspace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = *self.blas_handle.lock().unwrap_or_else(|e| e.into_inner()) {
            if let Ok(blas) = self.blas() {
                unsafe { (blas.cublasLtDestroy)(handle) };
            }
        }
        unsafe {
            (api.cuStreamDestroy_v2)(self.stream);
            (api.cuCtxDestroy_v2)(self.ctx);
        }
    }
}

/// Shape and dtype of a GEMM argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaDType {
    F32,
    F16,
    BF16,
}

impl CudaDType {
    pub fn cuda_data_type(self) -> c_int {
        match self {
            Self::F32 => super::blas::CUDA_R_32F,
            Self::F16 => super::blas::CUDA_R_16F,
            Self::BF16 => super::blas::CUDA_R_16BF,
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }

    pub fn kernel_suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
        }
    }
}

/// Optional cuBLASLt epilogue with a device-resident bias pointer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GemmEpilogue {
    pub kind: u32,
    pub bias_ptr: Option<CUdeviceptr>,
}
