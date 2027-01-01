//! `telvax.DeviceTensor`: a GPU buffer handed through Telvax by pointer.
//!
//! Frameworks that keep tensors on the GPU (PyTorch, CuPy, Numba, JAX, ...) describe them with
//! `__cuda_array_interface__`. A `DeviceTensor` records that description and keeps the source
//! object alive, and exposes the same interface again, so another framework can adopt the buffer
//! with no host round trip and no copy. It also speaks DLPack on device buffers: a CUDA capsule
//! becomes a `DeviceTensor` through `telvax.from_dlpack`, and `__dlpack__` hands one back to
//! PyTorch. The pointer is also adopted as a native device tensor, so a Telvax program can run its
//! own kernels without bringing the data through the host; `telvax.to_host` is the one explicit
//! device-to-host copy.

use std::sync::Arc;

use pyo3::exceptions::PyBufferError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyTuple};

use telvax_runtime::{DeviceKind, DeviceTensor as NativeDeviceTensor};

use crate::{TelvaxError, dlpack};

/// A Python object kept alive by a native device tensor while it is inside Telvax. Every use holds
/// the GIL; PyO3 attaches it when the value is dropped on another thread, as for DlpackOwner.
pub(crate) struct PyOwner(pub(crate) Py<PyAny>);
// SAFETY: the object is only dereferenced with the GIL attached.
unsafe impl Send for PyOwner {}
unsafe impl Sync for PyOwner {}

#[pyclass(module = "telvax", frozen)]
pub struct DeviceTensor {
    pub(crate) ptr: usize,
    pub(crate) shape: Vec<usize>,
    pub(crate) typestr: String,
    strides: Option<Vec<usize>>,
    pub(crate) readonly: bool,
    stream: Option<usize>,
    version: u32,
    /// `kDLGPU` or `kDLCUDA`, as reported by the producer.
    pub(crate) device_type: i32,
    pub(crate) device_id: i32,
    /// The object that owns the device memory, and calls the producer's
    /// deleter for a DLPack import when the last reference goes away.
    pub(crate) owner: Py<PyAny>,
    /// The native device tensor, so the buffer crosses into Telvax kernels without a host copy.
    pub(crate) native: Option<Arc<NativeDeviceTensor>>,
}

fn width_of(typestr: &str) -> PyResult<usize> {
    let bytes = typestr.as_bytes();
    let ok = bytes.len() >= 3
        && matches!(bytes[0], b'<' | b'>' | b'|')
        && matches!(bytes[1], b'b' | b'i' | b'u' | b'f' | b'c');
    if !ok {
        return Err(TelvaxError::new_err(format!("invalid typestr `{typestr}` in __cuda_array_interface__")));
    }
    typestr[2..].parse().map_err(|_| TelvaxError::new_err(format!("invalid typestr `{typestr}` in __cuda_array_interface__")))
}

impl DeviceTensor {
    pub fn from_cuda(obj: &Bound<'_, PyAny>) -> PyResult<DeviceTensor> {
        let iface = obj.getattr("__cuda_array_interface__")?;
        let dict = iface
            .cast::<PyDict>()
            .map_err(|_| TelvaxError::new_err("__cuda_array_interface__ must be a dict"))?;
        let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
            dict.get_item(k)?.ok_or_else(|| TelvaxError::new_err(format!("__cuda_array_interface__ has no `{k}`")))
        };
        let version: u32 = get("version")?.extract()?;
        if version < 2 {
            return Err(TelvaxError::new_err(format!("__cuda_array_interface__ version {version} is too old (need >= 2)")));
        }
        let typestr: String = get("typestr")?.extract()?;
        let width = width_of(&typestr)?;
        let shape: Vec<usize> = get("shape")?.extract()?;
        let (ptr, readonly): (usize, bool) = get("data")?.extract()?;
        let n: usize = shape.iter().product();
        if ptr == 0 && n > 0 {
            return Err(TelvaxError::new_err("null device pointer for a non-empty tensor"));
        }
        let strides = match dict.get_item("strides")? {
            Some(s) if !s.is_none() => {
                let strides: Vec<usize> = s.extract()?;
                if strides.len() != shape.len() {
                    return Err(TelvaxError::new_err("strides and shape have different lengths"));
                }
                Some(strides)
            }
            _ => None,
        };
        let stream = match dict.get_item("stream")? {
            Some(s) if !s.is_none() => Some(s.extract::<usize>()?),
            _ => None,
        };
        let _ = width;
        // `__cuda_array_interface__` has no device id. PyTorch, CuPy and Numba
        // all expose one on the source object; fall back to device 0 if they
        // do not, since a device ordinal cannot be inferred from the pointer.
        let device_id = obj
            .getattr("device")
            .ok()
            .and_then(|device| {
                device
                    .getattr("index")
                    .or_else(|_| device.getattr("id"))
                    .ok()
                    .and_then(|index| index.extract::<i32>().ok())
            })
            .unwrap_or(0);
        let native = NativeDeviceTensor::from_ptr(shape.clone(), ptr, DeviceKind::Cuda)
            .with_owner(Arc::new(PyOwner(obj.clone().unbind())))
            .with_device_id(device_id);
        Ok(DeviceTensor {
            ptr,
            shape,
            typestr,
            strides,
            readonly,
            stream,
            version,
            device_type: dlpack::K_DL_GPU,
            device_id,
            owner: obj.clone().unbind(),
            native: Some(Arc::new(native)),
        })
    }

    /// Adopts a CUDA DLPack capsule: `owner` is a strong reference to the
    /// producer's managed tensor, whose deleter keeps the memory alive.
    pub(crate) fn from_dlpack_import(
        ptr: usize,
        shape: Vec<usize>,
        typestr: &str,
        device_type: i32,
        device_id: i32,
        readonly: bool,
        owner: Py<PyAny>,
    ) -> DeviceTensor {
        let native = NativeDeviceTensor::from_ptr(shape.clone(), ptr, DeviceKind::Cuda)
            .with_owner(Arc::new(PyOwner(Python::attach(|py| owner.clone_ref(py)))))
            .with_device_id(device_id);
        DeviceTensor {
            ptr,
            shape,
            typestr: typestr.to_string(),
            strides: None,
            readonly,
            stream: None,
            version: 3,
            device_type,
            device_id,
            owner,
            native: Some(Arc::new(native)),
        }
    }

    /// Wraps a native device tensor coming back out of a Telvax program. The pointer is the same
    /// value the interpreter carried, not a new host or device allocation.
    pub(crate) fn from_native(owner: Py<PyAny>, t: Arc<NativeDeviceTensor>) -> DeviceTensor {
        DeviceTensor {
            ptr: t.device_ptr(),
            shape: t.shape().to_vec(),
            typestr: "<f4".to_string(),
            strides: None,
            readonly: false,
            stream: None,
            version: 3,
            device_type: dlpack::K_DL_GPU,
            device_id: t.device_id(),
            owner,
            native: Some(t),
        }
    }

    /// The native value passed into a Telvax program; cloning shares the device buffer.
    pub(crate) fn native(&self) -> Option<Arc<NativeDeviceTensor>> {
        self.native.clone()
    }

    /// A strong reference to the object owning the device buffer. Exported
    /// capsules keep this alive until the consumer calls our deleter.
    pub(crate) fn owner_ref(&self, py: Python<'_>) -> Py<PyAny> {
        self.owner.clone_ref(py)
    }
}

#[pymethods]
impl DeviceTensor {
    #[staticmethod]
    #[pyo3(name = "from_cuda")]
    fn py_from_cuda(obj: &Bound<'_, PyAny>) -> PyResult<DeviceTensor> {
        DeviceTensor::from_cuda(obj)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.shape.iter().copied())
    }

    #[getter]
    fn typestr(&self) -> &str {
        &self.typestr
    }

    /// Device address of the first element.
    #[getter]
    fn device_ptr(&self) -> usize {
        self.ptr
    }

    #[getter]
    fn readonly(&self) -> bool {
        self.readonly
    }

    /// NumPy-style name of the element type.
    #[getter]
    fn dtype(&self) -> &str {
        match self.typestr.as_str() {
            "<f4" => "float32",
            "<f8" => "float64",
            "|i1" => "int8",
            "<i2" => "int16",
            "<i4" => "int32",
            "<i8" => "int64",
            "|u1" => "uint8",
            "<u2" => "uint16",
            "<u4" => "uint32",
            "<u8" => "uint64",
            other => other,
        }
    }

    /// CUDA device ordinal from the producer's DLPack capsule (0 by default
    /// for `__cuda_array_interface__`, which does not carry one).
    #[getter]
    fn device_id(&self) -> i32 {
        self.device_id
    }

    /// The object that owns the device memory (kept alive by this tensor).
    #[getter]
    fn owner(&self, py: Python<'_>) -> Py<PyAny> {
        self.owner.clone_ref(py)
    }

    /// Whether this tensor is backed by a Telvax-allocated buffer on which kernels can run.
    #[getter]
    fn is_compute_ready(&self) -> bool {
        self.native.as_ref().is_some_and(|n| n.is_compute_ready())
    }

    /// DLPack capsule over the device buffer: `torch.from_dlpack()` adopts it
    /// without copying or going through the host. The capsule is a writable
    /// `dltensor_versioned` one by default (legacy `dltensor` on request), owns
    /// the buffer until adopted, and holds a strong reference to the device
    /// owner. A `stream` is accepted for protocol compatibility but Telvax has
    /// no kernels and does not synchronise the device: the owner is responsible
    /// for stream ordering. `copy=True` is refused (no device copy is made).
    #[pyo3(signature = (stream = None, *, max_version = None, dl_device = None, copy = None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if self.native.as_ref().is_some_and(|n| n.is_compute_ready() && !n.has_cuda_address()) {
            return Err(TelvaxError::new_err(
                "a Telvax-managed device buffer has no CUDA address; call telvax.to_host() to copy it to the host",
            ));
        }
        if let Some((device_type, device_id)) = dl_device
            && (device_type, device_id) != (self.device_type, self.device_id)
        {
            return Err(PyBufferError::new_err(format!(
                "a Telvax device tensor is on device ({}, {})",
                self.device_type, self.device_id
            )));
        }
        let _ = stream;
        let versioned = max_version.map(|(major, _)| major >= 1).unwrap_or(true);
        dlpack::export_device(py, self, versioned, copy.unwrap_or(false))
    }

    /// `(kDLGPU, device id)`: consumers check this before asking for a
    /// capsule; it matches the device value in the exported capsule.
    fn __dlpack_device__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        dlpack::device_gpu(py, self.device_id)
    }

    /// Whether the elements are densely packed in C order.
    #[getter]
    fn is_contiguous(&self) -> PyResult<bool> {
        let Some(strides) = &self.strides else { return Ok(true) };
        let mut expected = width_of(&self.typestr)?;
        let mut ok = true;
        for (dim, stride) in self.shape.iter().zip(strides).rev() {
            ok &= *stride == expected || *dim <= 1;
            expected *= dim;
        }
        Ok(ok)
    }

    /// Same description the buffer was adopted with, so any consumer can take it zero-copy.
    #[getter]
    fn __cuda_array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.native.as_ref().is_some_and(|n| n.is_compute_ready() && !n.has_cuda_address()) {
            return Err(TelvaxError::new_err(
                "a Telvax-managed device buffer has no CUDA address; call telvax.to_host() to copy it to the host",
            ));
        }
        let dict = PyDict::new(py);
        dict.set_item("version", self.version)?;
        dict.set_item("shape", PyTuple::new(py, self.shape.iter().copied())?)?;
        dict.set_item("typestr", &self.typestr)?;
        dict.set_item("data", (self.ptr, self.readonly))?;
        match &self.strides {
            Some(s) => dict.set_item("strides", PyTuple::new(py, s.iter().copied())?)?,
            None => dict.set_item("strides", py.None())?,
        }
        match self.stream {
            Some(s) => dict.set_item("stream", s)?,
            None => dict.set_item("stream", py.None())?,
        }
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!("<telvax.DeviceTensor shape={:?} typestr={} ptr=0x{:x}>", self.shape, self.typestr, self.ptr)
    }
}


/// Uploads a host tensor to a Telvax-managed device buffer. A DeviceTensor is passed through
/// unchanged (no host copy); host data is uploaded once by the native `to_device`.
#[pyfunction]
pub fn to_device(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if let Ok(d) = obj.cast::<DeviceTensor>() {
        return Ok(d.clone().unbind().into_any());
    }
    let value = {
        let converted = crate::tensor::tensor(py, obj, None)?;
        let t = converted
            .bind(py)
            .cast::<crate::tensor::Tensor>()
            .map_err(|_| TelvaxError::new_err("to_device needs a host tensor"))?;
        telvax_runtime::Value::Tensor(t.get().inner.clone())
    };
    let result = py.detach(move || telvax_runtime::device_tensor::call("std.tensor::to_device", &[value], telvax_runtime::Device::Gpu));
    let value = result
        .ok_or_else(|| TelvaxError::new_err("to_device needs a host tensor"))?
        .map_err(crate::runtime_err)?;
    crate::convert::value_to_py(py, value)
}

/// The one explicit device-to-host copy: a DeviceTensor becomes a host Tensor.
#[pyfunction]
pub fn to_host(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let d = obj
        .cast::<DeviceTensor>()
        .map_err(|_| TelvaxError::new_err("to_host needs a DeviceTensor"))?;
    let native = d
        .get()
        .native()
        .ok_or_else(|| TelvaxError::new_err("the DeviceTensor has no native buffer"))?;
    let value = telvax_runtime::Value::Native(telvax_runtime::Native::DeviceTensor(native));
    let result = py.detach(move || telvax_runtime::device_tensor::call("std.tensor::to_host", &[value], telvax_runtime::Device::Gpu));
    let value = result
        .ok_or_else(|| TelvaxError::new_err("to_host needs a DeviceTensor"))?
        .map_err(crate::runtime_err)?;
    crate::convert::value_to_py(py, value)
}
