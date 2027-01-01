//! Device-resident `Tensor[f32, ..]` values and the native kernels over them.
//!
//! A [`DeviceTensor`] is a dense row-major tensor whose elements live in a device buffer. It
//! records the shape, the device that owns the buffer, and a device address: a real `CUdeviceptr`
//! for a CUDA buffer (Telvax-allocated or adopted via DLPack / `__cuda_array_interface__`), or an
//! opaque handle for a `wgpu` buffer.
//!
//! Cloning a device tensor shares the same buffer (`Arc<CudaBuffer>` or `Arc<GpuBuf>`). Every
//! kernel allocates its result on the device and dispatches without bringing operands or results
//! through the host; [`DeviceTensor::to_host`] is the only device-to-host copy. A foreign CUDA
//! pointer is adopted without copying and refused by kernels until explicitly copied with
//! `to_device` (which uses `cuMemcpyDtoD_v2`, no host round trip).
//!
//! With `--features cuda`, kernels execute emitted PTX through the CUDA Driver API (RFC 0049,
//! #621/#622). With `--features gpu`, `wgpu` (Metal, Vulkan, DX12) runs the forward-only WGSL
//! kernels (#592). The two backends are independent.

use std::sync::Arc;
#[cfg(feature = "gpu")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "gpu")]
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "gpu")]
use crate::gpu::{self, Elementwise, Gpu, GpuBuf};

#[cfg(not(feature = "gpu"))]
#[derive(Clone, Copy)]
enum Elementwise {
    Add,
    Mul,
    Scale,
    Relu,
    Sigmoid,
}

#[cfg(feature = "cuda")]
use crate::cuda::{self, CudaBuffer, CudaContext, CudaDType, gemm};

/// The backend that owns a device tensor's buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    /// A buffer adopted from `__cuda_array_interface__` or a CUDA DLPack capsule, or allocated
    /// by Telvax's CUDA launcher.
    Cuda,
    /// A Vulkan buffer (the wgpu backend on Linux and Windows).
    Vulkan,
    /// A Metal buffer (the wgpu backend on macOS).
    Metal,
    /// A DirectX buffer.
    DirectX,
    /// Another or unknown wgpu backend.
    Other,
}

impl DeviceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Metal => "metal",
            Self::DirectX => "directx",
            Self::Other => "other",
        }
    }
}

/// Stand-in description of `__cuda_array_interface__` (RFC 0049 section 5).
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaArrayInterface {
    pub version: i32,
    pub shape: Vec<usize>,
    pub typestr: String,
    /// `(CUdeviceptr, read_only)`; pointer-equal to [`DeviceTensor::device_ptr`].
    pub data: (usize, bool),
    pub strides: Option<Vec<usize>>,
    pub stream: Option<u64>,
}

/// A dense tensor that lives on a device.
#[derive(Debug, Clone)]
pub struct DeviceTensor {
    shape: Vec<usize>,
    device: DeviceKind,
    /// Ordinal from an adopted DLPack/CUDA capsule or CUDA context; 0 for a wgpu buffer.
    device_id: i32,
    /// A real `CUdeviceptr` for CUDA buffers; an opaque process-local handle for wgpu buffers.
    /// Stable across kernels that read this tensor.
    ptr: usize,
    #[cfg(feature = "gpu")]
    buf: Option<Arc<GpuBuf>>,
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<Gpu>>,
    #[cfg(feature = "cuda")]
    dtype: CudaDType,
    #[cfg(feature = "cuda")]
    cuda_buf: Option<Arc<CudaBuffer>>,
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<CudaContext>>,
    /// An opaque owner token kept alive with an adopted foreign pointer, for example the Python
    /// object holding a CUDA buffer.
    owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

fn fail<T>(msg: impl Into<String>) -> Result<T, String> {
    Err(msg.into())
}

impl DeviceTensor {
    /// Copies host data to a new device buffer. This is an explicit upload, not an implicit one.
    #[cfg(feature = "gpu")]
    pub fn from_host(gpu: &Arc<Gpu>, shape: Vec<usize>, data: &[f32]) -> Result<Self, String> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return fail(format!(
                "shape {shape:?} needs {n} elements, got {}",
                data.len()
            ));
        }
        Ok(Self {
            shape,
            device: gpu.device_kind(),
            device_id: 0,
            ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
            buf: Some(Arc::new(gpu.upload(data))),
            gpu: Some(gpu.clone()),
            #[cfg(feature = "cuda")]
            dtype: CudaDType::F32,
            #[cfg(feature = "cuda")]
            cuda_buf: None,
            #[cfg(feature = "cuda")]
            cuda: None,
            owner: None,
        })
    }

    /// Wraps a buffer produced by a chained wgpu kernel so the result stays on the device.
    #[cfg(feature = "gpu")]
    pub(crate) fn from_buffer(gpu: &Arc<Gpu>, buf: GpuBuf, shape: Vec<usize>) -> Self {
        Self {
            shape,
            device: gpu.device_kind(),
            device_id: 0,
            ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
            buf: Some(Arc::new(buf)),
            gpu: Some(gpu.clone()),
            #[cfg(feature = "cuda")]
            dtype: CudaDType::F32,
            #[cfg(feature = "cuda")]
            cuda_buf: None,
            #[cfg(feature = "cuda")]
            cuda: None,
            owner: None,
        }
    }

    /// Allocates a CUDA buffer and uploads host `f32` data with `cuMemAlloc_v2` +
    /// `cuMemcpyHtoD_v2`. The tensor's `device_ptr()` is the real `CUdeviceptr`.
    #[cfg(feature = "cuda")]
    pub fn from_cuda_host(
        ctx: &Arc<CudaContext>,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<Self, String> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return fail(format!(
                "shape {shape:?} needs {n} elements, got {}",
                data.len()
            ));
        }
        let buf = Arc::new(CudaBuffer::from_f32(ctx, data).map_err(|e| e.message)?);
        Ok(Self {
            ptr: buf.device_ptr() as usize,
            shape,
            device: DeviceKind::Cuda,
            device_id: ctx.ordinal,
            #[cfg(feature = "gpu")]
            buf: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            dtype: CudaDType::F32,
            cuda_buf: Some(buf),
            cuda: Some(ctx.clone()),
            owner: None,
        })
    }

    /// Wraps a Telvax-owned CUDA buffer in a `DeviceTensor`.
    #[cfg(feature = "cuda")]
    pub fn from_cuda_buffer(
        ctx: &Arc<CudaContext>,
        buf: Arc<CudaBuffer>,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        if buf.device_id != ctx.ordinal {
            return fail(format!(
                "cuda: buffer is on device {}, context is on device {}",
                buf.device_id, ctx.ordinal
            ));
        }
        Ok(Self {
            ptr: buf.device_ptr() as usize,
            shape,
            device: DeviceKind::Cuda,
            device_id: ctx.ordinal,
            #[cfg(feature = "gpu")]
            buf: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            dtype: CudaDType::F32,
            cuda_buf: Some(buf),
            cuda: Some(ctx.clone()),
            owner: None,
        })
    }

    /// Uploads raw `f16`/`bf16` host bytes to a CUDA buffer.
    #[cfg(feature = "cuda")]
    pub fn from_cuda_bytes(
        ctx: &Arc<CudaContext>,
        shape: Vec<usize>,
        dtype: CudaDType,
        bytes: &[u8],
    ) -> Result<Self, String> {
        let n: usize = shape.iter().product();
        if bytes.len() != n * dtype.bytes() {
            return fail(format!(
                "shape {shape:?} {} needs {} bytes, got {}",
                dtype.name(),
                n * dtype.bytes(),
                bytes.len()
            ));
        }
        let buf = Arc::new(CudaBuffer::alloc_zeroed(ctx, bytes.len()).map_err(|e| e.message)?);
        buf.upload_bytes(bytes).map_err(|e| e.message)?;
        Ok(Self {
            ptr: buf.device_ptr() as usize,
            shape,
            device: DeviceKind::Cuda,
            device_id: ctx.ordinal,
            #[cfg(feature = "gpu")]
            buf: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            dtype,
            cuda_buf: Some(buf),
            cuda: Some(ctx.clone()),
            owner: None,
        })
    }

    /// Adopts a foreign device address (from `__cuda_array_interface__` or a CUDA DLPack capsule)
    /// without copying it. The caller must keep the memory alive; this value only records the
    /// address, device and shape. Kernels are refused on adopted buffers.
    pub fn from_ptr(shape: Vec<usize>, ptr: usize, device: DeviceKind) -> Self {
        Self {
            shape,
            device,
            device_id: 0,
            ptr,
            #[cfg(feature = "gpu")]
            buf: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "cuda")]
            dtype: CudaDType::F32,
            #[cfg(feature = "cuda")]
            cuda_buf: None,
            #[cfg(feature = "cuda")]
            cuda: None,
            owner: None,
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn device(&self) -> DeviceKind {
        self.device
    }

    /// Device ordinal of an adopted pointer or CUDA context; 0 for a Telvax wgpu buffer.
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Records the device ordinal of a foreign pointer adopted through a language bridge.
    pub fn with_device_id(mut self, device_id: i32) -> Self {
        self.device_id = device_id;
        self
    }

    /// A real `CUdeviceptr` for CUDA buffers (Telvax-owned or adopted), or the stable opaque
    /// buffer handle for a wgpu buffer.
    pub fn device_ptr(&self) -> usize {
        self.ptr
    }

    /// Attaches an opaque owner token to an adopted pointer, so a language bridge can keep the
    /// owning buffer alive while this value is on the other side of the boundary.
    pub fn with_owner(mut self, owner: Arc<dyn std::any::Any + Send + Sync>) -> Self {
        self.owner = Some(owner);
        self
    }

    /// The owner token attached by a language bridge, if any.
    pub fn owner(&self) -> Option<&Arc<dyn std::any::Any + Send + Sync>> {
        self.owner.as_ref()
    }

    /// Whether Telvax can run kernels on this tensor. Adopted foreign pointers are carried only.
    pub fn is_compute_ready(&self) -> bool {
        #[cfg(feature = "gpu")]
        if self.buf.is_some() {
            return true;
        }
        #[cfg(feature = "cuda")]
        if self.cuda_buf.is_some() {
            return true;
        }
        false
    }

    /// Whether this tensor carries a real `CUdeviceptr` suitable for pointer-equality DLPack /
    /// `__cuda_array_interface__` export.
    #[cfg(feature = "cuda")]
    pub fn has_cuda_address(&self) -> bool {
        self.device == DeviceKind::Cuda && self.ptr != 0
    }

    /// `__cuda_array_interface__` description with pointer equality to [`Self::device_ptr`].
    /// Telvax-managed `wgpu` buffers have no CUDA address and are refused.
    #[cfg(feature = "cuda")]
    pub fn cuda_array_interface(&self) -> Result<CudaArrayInterface, String> {
        if !self.has_cuda_address() {
            return fail(
                "a Telvax-managed wgpu buffer has no CUDA address; call std.tensor.to_host() to copy it to the host",
            );
        }
        Ok(CudaArrayInterface {
            version: 2,
            shape: self.shape.clone(),
            typestr: match self.dtype {
                CudaDType::F32 => "<f4".into(),
                CudaDType::F16 | CudaDType::BF16 => "<f2".into(),
            },
            data: (self.ptr, false),
            strides: None,
            stream: None,
        })
    }

    /// `(kDLGPU, device_id)` for DLPack export.
    #[cfg(feature = "cuda")]
    pub fn dlpack_device(&self) -> Option<(i32, i32)> {
        self.has_cuda_address().then_some((1, self.device_id))
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn device_buffer(&self) -> Option<&Arc<GpuBuf>> {
        self.buf.as_ref()
    }

    #[cfg(feature = "cuda")]
    pub fn context(&self) -> Option<Arc<CudaContext>> {
        self.cuda.clone()
    }

    #[cfg(feature = "cuda")]
    pub fn buffer(&self) -> Option<&Arc<CudaBuffer>> {
        self.cuda_buf.as_ref()
    }

    #[cfg(feature = "cuda")]
    pub fn dtype(&self) -> CudaDType {
        self.dtype
    }

    #[cfg(feature = "gpu")]
    fn managed(&self, op: &str) -> Result<(&Arc<GpuBuf>, &Arc<Gpu>), String> {
        match (&self.buf, &self.gpu) {
            (Some(buf), Some(gpu)) => Ok((buf, gpu)),
            _ => fail(format!(
                "`{op}` needs a Telvax-allocated device buffer; adopted {} pointers are carried without copy (call to_device first)",
                self.device.as_str()
            )),
        }
    }

    /// Explicitly copies an adopted CUDA pointer on the same device into a Telvax-owned buffer
    /// via `cuMemcpyDtoD_v2` — no host round trip.
    #[cfg(feature = "cuda")]
    pub fn to_device_from_cuda(&self, ctx: &Arc<CudaContext>) -> Result<Self, String> {
        if self.device != DeviceKind::Cuda || self.ptr == 0 {
            return fail(format!(
                "std.tensor.to_device: expected an adopted CUDA pointer, found {}",
                self.device.as_str()
            ));
        }
        if self.device_id != ctx.ordinal {
            return fail(format!(
                "std.tensor.to_device: adopted pointer is on device {}, context is on device {}; cross-device copies are not supported",
                self.device_id, ctx.ordinal
            ));
        }
        let bytes = self.len() * self.dtype.bytes();
        let buf = Arc::new(CudaBuffer::alloc_zeroed(ctx, bytes).map_err(|e| e.message)?);
        buf.copy_from_device(self.ptr as u64, bytes)
            .map_err(|e| e.message)?;
        Ok(Self {
            ptr: buf.device_ptr() as usize,
            shape: self.shape.clone(),
            device: DeviceKind::Cuda,
            device_id: ctx.ordinal,
            #[cfg(feature = "gpu")]
            buf: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            dtype: self.dtype,
            cuda_buf: Some(buf),
            cuda: Some(ctx.clone()),
            owner: None,
        })
    }

    /// The one explicit device-to-host copy. On CUDA: `cuStreamSynchronize` then
    /// `cuMemcpyDtoH_v2`; adopted CUDA pointers are refused with a named error.
    pub fn to_host(&self) -> Result<Vec<f32>, String> {
        #[cfg(feature = "cuda")]
        if self.device == DeviceKind::Cuda {
            let buf = self.cuda_buf.as_ref().ok_or_else(|| {
                format!(
                    "std.tensor.to_host: adopted cuda pointers are carried without copy (call to_device first)"
                )
            })?;
            let n = self.len();
            match self.dtype {
                CudaDType::F32 => {
                    let mut out = vec![0.0f32; n];
                    buf.download_f32(&mut out).map_err(|e| e.message)?;
                    return Ok(out);
                }
                CudaDType::F16 | CudaDType::BF16 => {
                    let mut raw = vec![0u8; n * 2];
                    buf.download_bytes(&mut raw).map_err(|e| e.message)?;
                    return Ok(raw
                        .chunks_exact(2)
                        .map(|c| {
                            let bits = u16::from_le_bytes([c[0], c[1]]);
                            if self.dtype == CudaDType::F16 {
                                half::f16::from_bits(bits).to_f32()
                            } else {
                                half::bf16::from_bits(bits).to_f32()
                            }
                        })
                        .collect());
                }
            }
        }
        #[cfg(feature = "gpu")]
        {
            let (buf, gpu) = self.managed("to_host")?;
            gpu.download(buf)
        }
        #[cfg(not(feature = "gpu"))]
        fail("to_host: no device backend compiled (enable `gpu` or `cuda`)")
    }

    /// Allocates a zeroed CUDA buffer with this tensor's shape.
    #[cfg(feature = "cuda")]
    pub fn zeros_like(&self) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair("zeros_like")?;
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, buf.bytes).map_err(|e| e.message)?);
        Self::from_cuda_buffer(&ctx, out, self.shape.clone())
    }

    /// Allocates a CUDA buffer filled with `1.0` via `cuMemsetD32_v2` (no host copy).
    #[cfg(feature = "cuda")]
    pub fn ones_like(&self) -> Result<Self, String> {
        let out = self.zeros_like()?;
        out.cuda_buf
            .as_ref()
            .unwrap()
            .fill_one_f32()
            .map_err(|e| e.message)?;
        Ok(out)
    }

    /// `1.0` where `x > 0`, else `0.0`, using the `gt_zero_f32` PTX kernel.
    #[cfg(feature = "cuda")]
    pub fn gt_zero(&self) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair("gt_zero")?;
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, buf.bytes).map_err(|e| e.message)?);
        ctx.launch(
            "gt_zero_f32",
            &[
                cuda::launch::KernelParam::U64(buf.device_ptr()),
                cuda::launch::KernelParam::U64(out.device_ptr()),
                cuda::launch::KernelParam::I32(self.len() as i32),
            ],
            (cuda::launch::grid_for_elementwise(self.len()), 1, 1),
            (cuda::launch::BLOCK, 1, 1),
        )
        .map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, self.shape.clone())
    }

    /// Broadcasts a one-element CUDA reduction result to `shape` with `broadcast_f32`, or returns
    /// this tensor when the shapes already match.
    #[cfg(feature = "cuda")]
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, String> {
        if self.shape == shape {
            return Ok(self.clone());
        }
        if self.len() != 1 {
            return fail(format!(
                "std.autograd: cannot broadcast device tensor shape {:?} to {:?} without a strided kernel",
                self.shape, shape
            ));
        }
        let (ctx, buf) = self.cuda_pair("broadcast_to")?;
        let n: usize = shape.iter().product();
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, n * 4).map_err(|e| e.message)?);
        ctx.launch(
            "broadcast_f32",
            &[
                cuda::launch::KernelParam::U64(buf.device_ptr()),
                cuda::launch::KernelParam::U64(out.device_ptr()),
                cuda::launch::KernelParam::I32(n as i32),
            ],
            (cuda::launch::grid_for_elementwise(n), 1, 1),
            (cuda::launch::BLOCK, 1, 1),
        )
        .map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, shape.to_vec())
    }

    /// Returns a new CUDA tensor containing the transpose of the last two dimensions.
    #[cfg(feature = "cuda")]
    pub fn transpose_last_two(&self) -> Result<Self, String> {
        let rank = self.shape.len();
        if rank < 2 {
            return fail("transpose needs rank >= 2");
        }
        let (ctx, buf) = self.cuda_pair("transpose")?;
        let (m, k) = (self.shape[rank - 2], self.shape[rank - 1]);
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, buf.bytes).map_err(|e| e.message)?);
        ctx.launch(
            "transpose_2d_f32",
            &[
                cuda::launch::KernelParam::U64(buf.device_ptr()),
                cuda::launch::KernelParam::U64(out.device_ptr()),
                cuda::launch::KernelParam::I32(m as i32),
                cuda::launch::KernelParam::I32(k as i32),
            ],
            (cuda::launch::grid_for_elementwise(m * k), 1, 1),
            (cuda::launch::BLOCK, 1, 1),
        )
        .map_err(|e| e.message)?;
        let mut shape = self.shape.clone();
        shape.swap(rank - 2, rank - 1);
        Self::from_cuda_buffer(&ctx, out, shape)
    }

    #[cfg(feature = "cuda")]
    fn cuda_pair(&self, op: &str) -> Result<(Arc<CudaContext>, &Arc<CudaBuffer>), String> {
        match (&self.cuda, &self.cuda_buf) {
            (Some(ctx), Some(buf)) => Ok((ctx.clone(), buf)),
            _ => fail(format!(
                "`{op}` needs a Telvax-allocated CUDA buffer; adopted {} pointers are carried without copy (call to_device first)",
                self.device.as_str()
            )),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_binary(&self, op: &str, other: &Self) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair(op)?;
        let (ctx2, rhs) = other.cuda_pair(op)?;
        if ctx.ordinal != ctx2.ordinal || self.dtype != other.dtype {
            return fail(format!(
                "`{op}`: operands must be on the same CUDA device with the same dtype"
            ));
        }
        if self.shape != other.shape {
            return fail(format!(
                "`{op}`: shapes differ: {:?} and {:?}",
                self.shape, other.shape
            ));
        }
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, buf.bytes).map_err(|e| e.message)?);
        gemm::elementwise(&ctx, op, self.dtype, buf, Some(rhs), &out, self.len(), 0.0)
            .map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, self.shape.clone())
    }

    #[cfg(feature = "cuda")]
    fn cuda_unary(&self, op: &str, scalar: f32) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair(op)?;
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, buf.bytes).map_err(|e| e.message)?);
        gemm::elementwise(&ctx, op, self.dtype, buf, None, &out, self.len(), scalar)
            .map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, self.shape.clone())
    }

    fn unary(&self, op: Elementwise, what: &str, scalar: f32) -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        if self.cuda_buf.is_some() {
            let name = match op {
                Elementwise::Scale => "scale",
                Elementwise::Relu => "relu",
                Elementwise::Sigmoid => "sigmoid",
                _ => return fail(format!("`{what}` has no CUDA kernel")),
            };
            return self.cuda_unary(name, scalar);
        }
        #[cfg(feature = "gpu")]
        {
            let (buf, gpu) = self.managed(what)?;
            let out = gpu.elementwise_buf(op, buf, None, scalar);
            return Ok(Self {
                shape: self.shape.clone(),
                device: self.device,
                device_id: self.device_id,
                ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
                buf: Some(Arc::new(out)),
                gpu: Some(gpu.clone()),
                #[cfg(feature = "cuda")]
                dtype: CudaDType::F32,
                #[cfg(feature = "cuda")]
                cuda_buf: None,
                #[cfg(feature = "cuda")]
                cuda: None,
                owner: None,
            });
        }
        #[cfg(not(feature = "gpu"))]
        fail("`{what}` needs a device backend compiled")
    }

    fn binary(&self, op: Elementwise, other: &Self, what: &str) -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        if self.cuda_buf.is_some() || other.cuda_buf.is_some() {
            let name = match op {
                Elementwise::Add => "add",
                Elementwise::Mul => "mul",
                _ => return fail(format!("`{what}` has no CUDA kernel")),
            };
            return self.cuda_binary(name, other);
        }
        #[cfg(feature = "gpu")]
        {
            let (buf, gpu) = self.managed(what)?;
            let (rhs, _) = other.managed(what)?;
            if self.shape != other.shape {
                return fail(format!(
                    "`{what}`: shapes differ: {:?} and {:?}",
                    self.shape, other.shape
                ));
            }
            let out = gpu.elementwise_buf(op, buf, Some(rhs), 0.0);
            return Ok(Self {
                shape: self.shape.clone(),
                device: self.device,
                device_id: self.device_id,
                ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
                buf: Some(Arc::new(out)),
                gpu: Some(gpu.clone()),
                #[cfg(feature = "cuda")]
                dtype: CudaDType::F32,
                #[cfg(feature = "cuda")]
                cuda_buf: None,
                #[cfg(feature = "cuda")]
                cuda: None,
                owner: None,
            });
        }
        #[cfg(not(feature = "gpu"))]
        fail("`{what}` needs a device backend compiled")
    }

    /// Element-wise sum, on the device.
    pub fn add(&self, other: &Self) -> Result<Self, String> {
        self.binary(Elementwise::Add, other, "add")
    }

    /// Element-wise difference, on the device.
    #[cfg(feature = "cuda")]
    pub fn sub(&self, other: &Self) -> Result<Self, String> {
        self.cuda_binary("sub", other)
    }

    /// Element-wise product, on the device.
    pub fn mul(&self, other: &Self) -> Result<Self, String> {
        self.binary(Elementwise::Mul, other, "mul")
    }

    /// Element-wise quotient, on the device.
    #[cfg(feature = "cuda")]
    pub fn div(&self, other: &Self) -> Result<Self, String> {
        self.cuda_binary("div", other)
    }

    /// Every element times `scalar`, on the device.
    pub fn scale(&self, scalar: f32) -> Result<Self, String> {
        self.unary(Elementwise::Scale, "scale", scalar)
    }

    /// `relu` on the device.
    pub fn relu(&self) -> Result<Self, String> {
        self.unary(Elementwise::Relu, "relu", 0.0)
    }

    /// `sigmoid` on the device.
    pub fn sigmoid(&self) -> Result<Self, String> {
        self.unary(Elementwise::Sigmoid, "sigmoid", 0.0)
    }

    /// Deterministic pairwise-128 `sum` (or `mean`) into a 1-element CUDA buffer.
    #[cfg(feature = "cuda")]
    pub fn reduce_sum(&self, mean: bool) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair(if mean { "mean" } else { "sum" })?;
        if self.dtype != CudaDType::F32 {
            return fail("CUDA reductions are supported for f32 in v1");
        }
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, 4).map_err(|e| e.message)?);
        gemm::reduce_sum(&ctx, buf, &out, self.len(), mean).map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, vec![1]).map(|t| {
            let mut t = t;
            t.device_id = self.device_id;
            t
        })
    }

    /// Deterministic pairwise-128 `dot` into a 1-element CUDA buffer.
    #[cfg(feature = "cuda")]
    pub fn dot(&self, other: &Self) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair("dot")?;
        let (_, rhs) = other.cuda_pair("dot")?;
        if self.len() != other.len() || self.dtype != other.dtype {
            return fail("`dot`: shapes and dtypes must match");
        }
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, 4).map_err(|e| e.message)?);
        gemm::reduce_dot(&ctx, buf, rhs, &out, self.len()).map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, vec![1])
    }

    /// Softmax on the device (`rows` x `cols`).
    #[cfg(feature = "cuda")]
    pub fn softmax(&self, rows: usize, cols: usize) -> Result<Self, String> {
        let (ctx, buf) = self.cuda_pair("softmax")?;
        if self.len() != rows * cols || self.dtype != CudaDType::F32 {
            return fail("`softmax` needs an f32 CUDA tensor matching rows * cols");
        }
        let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, buf.bytes).map_err(|e| e.message)?);
        gemm::softmax(&ctx, buf, &out, rows, cols).map_err(|e| e.message)?;
        Self::from_cuda_buffer(&ctx, out, self.shape.clone())
    }

    /// `[m, k] x [k, n]` row-major, on the device.
    pub fn matmul(&self, other: &Self) -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        if self.cuda_buf.is_some() || other.cuda_buf.is_some() {
            let (ctx, buf) = self.cuda_pair("matmul")?;
            let (ctx2, rhs) = other.cuda_pair("matmul")?;
            if ctx.ordinal != ctx2.ordinal || self.dtype != other.dtype {
                return fail(
                    "`matmul`: operands must be on the same CUDA device with the same dtype",
                );
            }
            let [m, k] = self.shape[..] else {
                return fail("`matmul` needs a matrix as its first argument");
            };
            let (k2, n, vector) = match other.shape[..] {
                [k2, n] => (k2, n, false),
                [k2] => (k2, 1, true),
                _ => return fail("`matmul` needs a matrix or a vector as its second argument"),
            };
            if k != k2 {
                return fail(format!("`matmul` inner dimensions differ: {k} and {k2}"));
            }
            let out_len = m * n;
            let out = Arc::new(
                CudaBuffer::alloc_zeroed(&ctx, out_len * self.dtype.bytes())
                    .map_err(|e| e.message)?,
            );
            gemm::matmul(&ctx, self.dtype, buf, rhs, &out, m, k, n).map_err(|e| e.message)?;
            return Self::from_cuda_buffer(&ctx, out, if vector { vec![m] } else { vec![m, n] });
        }
        #[cfg(feature = "gpu")]
        {
            let (buf, gpu) = self.managed("matmul")?;
            let (rhs, _) = other.managed("matmul")?;
            let [m, k] = self.shape[..] else {
                return fail("`matmul` needs a matrix as its first argument");
            };
            let (k2, n, vector) = match other.shape[..] {
                [k2, n] => (k2, n, false),
                [k2] => (k2, 1, true),
                _ => return fail("`matmul` needs a matrix or a vector as its second argument"),
            };
            if k != k2 {
                return fail(format!("`matmul` inner dimensions differ: {k} and {k2}"));
            }
            return Ok(Self {
                shape: if vector { vec![m] } else { vec![m, n] },
                device: self.device,
                device_id: self.device_id,
                ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
                buf: Some(Arc::new(gpu.matmul_buf(buf, rhs, m, k, n))),
                gpu: Some(gpu.clone()),
                #[cfg(feature = "cuda")]
                dtype: CudaDType::F32,
                #[cfg(feature = "cuda")]
                cuda_buf: None,
                #[cfg(feature = "cuda")]
                cuda: None,
                owner: None,
            });
        }
        #[cfg(not(feature = "gpu"))]
        fail("`matmul` needs a device backend compiled")
    }
}

/// The `std.tensor` operations that run on device tensors. `None` means the arguments were host
/// tensors (or the operation is not a device operation), so the regular implementation runs.
#[cfg(any(feature = "gpu", feature = "cuda"))]
pub fn call(
    path: &str,
    args: &[crate::value::Value],
    _interp_device: crate::interp::Device,
) -> Option<Result<crate::value::Value, crate::interp::RuntimeError>> {
    use crate::value::{Native, TensorVal, Value};

    fn device(v: &Value) -> Option<&Arc<DeviceTensor>> {
        match v {
            Value::Native(Native::DeviceTensor(t)) => Some(t),
            _ => None,
        }
    }
    fn convert<T>(r: Result<T, String>) -> Result<T, crate::interp::RuntimeError> {
        r.map_err(crate::interp::RuntimeError::new)
    }
    fn wrap(t: DeviceTensor) -> Value {
        Value::Native(Native::DeviceTensor(Arc::new(t)))
    }
    let name = path.rsplit("::").next()?;
    // Never copy implicitly when host and device operands are mixed.
    if args
        .iter()
        .any(|v| matches!(v, Value::Native(Native::DeviceTensor(_))))
        && args.iter().any(|v| matches!(v, Value::Tensor(_)))
    {
        return Some(Err(crate::interp::RuntimeError::new(format!(
            "std.autograd: cannot mix host Tensor and device DeviceTensor in {name}; call to_device or to_host explicitly"
        ))));
    }
    match name {
        "to_device" => {
            let t = match args.first()? {
                Value::Tensor(t) => t,
                _ => return None,
            };
            #[cfg(feature = "cuda")]
            if _interp_device == crate::interp::Device::Cuda || cuda::requested() {
                let ctx = match cuda::global() {
                    Ok(c) => c,
                    Err(e) => return Some(Err(crate::interp::RuntimeError::new(e.message))),
                };
                let data = match t.f32_slice() {
                    Some(s) => s,
                    None => {
                        return Some(Err(crate::interp::RuntimeError::new(
                            "`to_device` needs an f32 tensor",
                        )));
                    }
                };
                return Some(
                    DeviceTensor::from_cuda_host(&ctx, t.shape.clone(), data)
                        .map(wrap)
                        .map_err(crate::interp::RuntimeError::new),
                );
            }
            #[cfg(feature = "gpu")]
            {
                let gpu = match gpu::global() {
                    Ok(g) => g,
                    Err(e) => return Some(Err(crate::interp::RuntimeError::new(e))),
                };
                let data = match t.f32_slice() {
                    Some(s) => s,
                    None => {
                        return Some(Err(crate::interp::RuntimeError::new(
                            "`to_device` needs an f32 tensor",
                        )));
                    }
                };
                return Some(
                    DeviceTensor::from_host(&gpu, t.shape.clone(), data)
                        .map(wrap)
                        .map_err(crate::interp::RuntimeError::new),
                );
            }
            #[cfg(not(feature = "gpu"))]
            return Some(Err(crate::interp::RuntimeError::new(
                "std.tensor.to_device: enable the `cuda` feature for --device cuda",
            )));
        }
        "to_host" => {
            let t = device(args.first()?)?;
            return Some(
                t.to_host()
                    .map(|data| {
                        Value::Tensor(Arc::new(TensorVal::from_f32(t.shape().to_vec(), data)))
                    })
                    .map_err(crate::interp::RuntimeError::new),
            );
        }
        "add" | "sub" | "mul" | "div" | "scale" | "relu" | "sigmoid" | "matmul" | "sum"
        | "mean" | "dot" | "softmax" => {
            let a = device(args.first()?)?;
            let out = match name {
                "add" => a.add(device(args.get(1)?)?),
                "sub" => {
                    #[cfg(feature = "cuda")]
                    {
                        a.sub(device(args.get(1)?)?)
                    }
                    #[cfg(not(feature = "cuda"))]
                    return None;
                }
                "mul" => a.mul(device(args.get(1)?)?),
                "div" => {
                    #[cfg(feature = "cuda")]
                    {
                        a.div(device(args.get(1)?)?)
                    }
                    #[cfg(not(feature = "cuda"))]
                    return None;
                }
                "scale" => {
                    let s = match args.get(1) {
                        Some(Value::Float(x)) => *x as f32,
                        Some(Value::Int(i)) => *i as f32,
                        _ => return None,
                    };
                    a.scale(s)
                }
                "relu" => a.relu(),
                "sigmoid" => a.sigmoid(),
                "matmul" => a.matmul(device(args.get(1)?)?),
                "sum" => {
                    #[cfg(feature = "cuda")]
                    {
                        a.reduce_sum(false)
                    }
                    #[cfg(not(feature = "cuda"))]
                    return None;
                }
                "mean" => {
                    #[cfg(feature = "cuda")]
                    {
                        a.reduce_sum(true)
                    }
                    #[cfg(not(feature = "cuda"))]
                    return None;
                }
                "dot" => {
                    #[cfg(feature = "cuda")]
                    {
                        a.dot(device(args.get(1)?)?)
                    }
                    #[cfg(not(feature = "cuda"))]
                    return None;
                }
                _ => {
                    #[cfg(feature = "cuda")]
                    {
                        let rows = a
                            .shape()
                            .iter()
                            .take(a.shape().len().saturating_sub(1))
                            .product();
                        let cols = a.shape().last().copied().unwrap_or(0);
                        a.softmax(rows, cols)
                    }
                    #[cfg(not(feature = "cuda"))]
                    return None;
                }
            };
            return Some(convert(out).map(wrap));
        }
        _ => None,
    }
}
