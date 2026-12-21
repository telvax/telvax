//! Device-resident `Tensor[f32, ..]` values and the native kernels over them.
//!
//! A [`DeviceTensor`] is a dense row-major `f32` tensor whose elements live in a GPU buffer. It
//! records three things the native representation needs: the shape, the device that owns the
//! buffer, and a device address (a foreign CUDA/DLPack pointer when one was imported, or an opaque
//! handle for a buffer Telvax allocated itself).
//!
//! Cloning a device tensor shares the same buffer. Every kernel below allocates its result on the
//! device and dispatches without bringing operands or results through the host; [`DeviceTensor::to_host`]
//! is the only device-to-host copy. `DeviceTensor::from_ptr` adopts a foreign device address without
//! copying it, but Telvax does not execute kernels on a buffer it did not allocate: callers copy
//! explicitly before doing arithmetic. This is the same rule DLPack imports follow (no silent host
//! copy, no silent change of device).
//!
//! The compute backend is `wgpu`: Vulkan on Linux and Windows (NVIDIA and AMD), Metal on macOS and
//! DirectX on Windows where available. Generating PTX for the CUDA driver API is a separate path in
//! `telvax_accel`; no ROCm kernel path is added until a supported AMD GPU and distribution are
//! chosen.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::gpu::{self, Elementwise, Gpu, GpuBuf};

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

/// The backend that owns a device tensor's buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    /// A buffer adopted from `__cuda_array_interface__` or a CUDA DLPack capsule.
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

/// A dense `f32` tensor that lives on a device.
#[derive(Debug, Clone)]
pub struct DeviceTensor {
    shape: Vec<usize>,
    device: DeviceKind,
    /// Ordinal from an adopted DLPack/CUDA capsule; 0 for a buffer Telvax allocated.
    device_id: i32,
    /// A real device address for an adopted CUDA/DLPack buffer; for a buffer allocated by Telvax
    /// this is an opaque, process-local handle. It is stable across kernels that read this tensor.
    ptr: usize,
    /// Present when the buffer was allocated by Telvax's wgpu backend and kernels can run on it.
    buf: Option<Arc<GpuBuf>>,
    /// The device the kernels run on, when `buf` is present.
    gpu: Option<Arc<Gpu>>,
    /// An opaque owner token kept alive with an adopted foreign pointer, for example the Python
    /// object holding a CUDA buffer. Kernels never read it; it keeps borrowed memory alive when
    /// the value crosses a language boundary and back.
    owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

fn fail<T>(msg: impl Into<String>) -> Result<T, String> {
    Err(msg.into())
}

impl DeviceTensor {
    /// Copies host data to a new device buffer. This is an explicit upload, not an implicit one.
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
            owner: None,
        })
    }

    /// Wraps a buffer produced by a chained kernel so the result stays on the device.
    pub(crate) fn from_buffer(gpu: &Arc<Gpu>, buf: GpuBuf, shape: Vec<usize>) -> Self {
        Self {
            shape,
            device: gpu.device_kind(),
            device_id: 0,
            ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
            buf: Some(Arc::new(buf)),
            gpu: Some(gpu.clone()),
            owner: None,
        }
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
            buf: None,
            gpu: None,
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

    /// Device ordinal of an adopted pointer, or 0 for a Telvax-allocated buffer.
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Records the device ordinal of a foreign pointer adopted through a language bridge.
    pub fn with_device_id(mut self, device_id: i32) -> Self {
        self.device_id = device_id;
        self
    }

    /// The device address (adopted buffers) or the stable buffer handle (Telvax buffers).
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
        self.buf.is_some()
    }

    /// The buffer behind a Telvax-allocated tensor, for chained kernels that keep intermediates on
    /// the device. Adopted foreign pointers have no such buffer.
    pub(crate) fn device_buffer(&self) -> Option<&Arc<GpuBuf>> {
        self.buf.as_ref()
    }

    fn managed(&self, op: &str) -> Result<(&Arc<GpuBuf>, &Arc<Gpu>), String> {
        match (&self.buf, &self.gpu) {
            (Some(buf), Some(gpu)) => Ok((buf, gpu)),
            _ => fail(format!(
                "`{op}` needs a Telvax-allocated device buffer; adopted {} pointers are carried without copy (call to_host first)",
                self.device.as_str()
            )),
        }
    }

    /// The one explicit device-to-host copy.
    pub fn to_host(&self) -> Result<Vec<f32>, String> {
        let (buf, gpu) = self.managed("to_host")?;
        gpu.download(buf)
    }

    fn unary(&self, op: Elementwise, what: &str, scalar: f32) -> Result<Self, String> {
        let (buf, gpu) = self.managed(what)?;
        let out = gpu.elementwise_buf(op, buf, None, scalar);
        Ok(Self {
            shape: self.shape.clone(),
            device: self.device,
            device_id: self.device_id,
            ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
            buf: Some(Arc::new(out)),
            gpu: Some(gpu.clone()),
            owner: None,
        })
    }

    fn binary(&self, op: Elementwise, other: &Self, what: &str) -> Result<Self, String> {
        let (buf, gpu) = self.managed(what)?;
        let (rhs, _) = other.managed(what)?;
        if self.shape != other.shape {
            return fail(format!(
                "`{what}`: shapes differ: {:?} and {:?}",
                self.shape, other.shape
            ));
        }
        let out = gpu.elementwise_buf(op, buf, Some(rhs), 0.0);
        Ok(Self {
            shape: self.shape.clone(),
            device: self.device,
            device_id: self.device_id,
            ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
            buf: Some(Arc::new(out)),
            gpu: Some(gpu.clone()),
            owner: None,
        })
    }

    /// Element-wise sum, on the device.
    pub fn add(&self, other: &Self) -> Result<Self, String> {
        self.binary(Elementwise::Add, other, "add")
    }

    /// Element-wise product, on the device.
    pub fn mul(&self, other: &Self) -> Result<Self, String> {
        self.binary(Elementwise::Mul, other, "mul")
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

    /// `[m, k] x [k, n]` row-major, on the device. The interpreter computes the same product in
    /// `f64`; the device kernel uses `f32`, so results agree to single-precision tolerances.
    pub fn matmul(&self, other: &Self) -> Result<Self, String> {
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
        Ok(Self {
            shape: if vector { vec![m] } else { vec![m, n] },
            device: self.device,
            device_id: self.device_id,
            ptr: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize,
            buf: Some(Arc::new(gpu.matmul_buf(buf, rhs, m, k, n))),
            gpu: Some(gpu.clone()),
            owner: None,
        })
    }
}

/// The `std.tensor` operations that run on device tensors. `None` means the arguments were host
/// tensors (or the operation is not a device operation), so the regular implementation runs.
pub fn call(
    path: &str,
    args: &[crate::value::Value],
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
    match name {
        "to_device" => {
            let t = match args.first()? {
                Value::Tensor(t) => t,
                _ => return None,
            };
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
            Some(
                DeviceTensor::from_host(&gpu, t.shape.clone(), data)
                    .map(wrap)
                    .map_err(crate::interp::RuntimeError::new),
            )
        }
        "to_host" => {
            let t = device(args.first()?)?;
            Some(
                t.to_host()
                    .map(|data| {
                        Value::Tensor(Arc::new(TensorVal::from_f32(t.shape().to_vec(), data)))
                    })
                    .map_err(crate::interp::RuntimeError::new),
            )
        }
        "add" | "mul" | "scale" | "relu" | "sigmoid" | "matmul" => {
            let a = device(args.first()?)?;
            let out = match name {
                "add" => a.add(device(args.get(1)?)?),
                "mul" => a.mul(device(args.get(1)?)?),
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
                _ => a.matmul(device(args.get(1)?)?),
            };
            Some(convert(out).map(wrap))
        }
        _ => None,
    }
}
