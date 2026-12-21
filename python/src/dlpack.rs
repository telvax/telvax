//! DLPack: the zero-copy exchange protocol spoken by NumPy, PyTorch and JAX.
//!
//! The capsule handed out by `Tensor.__dlpack__` points straight at the Arrow
//! buffer. We export `DLManagedTensorVersioned` (DLPack 1.0) by default: legacy
//! `dltensor` capsules have no way to signal writability and NumPy imports them
//! as read-only. A consumer asking for `max_version=(0, x)` gets the legacy
//! struct instead. No framework converts through NumPy on the way in or out.
//!
//! # Lifetime and mutability
//!
//! * Export (`__dlpack__`) keeps the Arrow array alive with an owner stored in
//!   the capsule's Rust allocation. The capsule destructor frees it only while
//!   it is still named `dltensor_versioned` / `dltensor`. A consumer that adopts
//!   the buffer renames it to `used_dltensor_versioned` / `used_dltensor` and
//!   calls the deleter itself; the two paths are exclusive, so the memory is
//!   freed exactly once.
//! * Import (`from_dlpack`) renames the producer's capsule to its `used_...`
//!   name and keeps a strong reference to it. The producer's destructor therefore
//!   does nothing; the imported Arrow buffer calls the producer's `deleter`
//!   when the last Telvax reference goes away. If the producer drops the
//!   capsule (or the Python object it came from) right after the import, the
//!   buffer is still valid: the deleter holds the producer's own reference.
//! * Both directions are writable: there is one buffer, not two. A write from
//!   either side is immediately visible on the other. A read-only producer is
//!   not advertised as such (Telvax has no read-only tensor type), so do not
//!   write through an imported DLPack capsule whose producer says it is
//!   read-only.
//! * CPU capsules (`kDLCPU`) are imported as `Tensor`s over their host buffers.
//!   Device capsules (`kDLGPU` / `kDLCUDA`) are imported as `DeviceTensor`s that
//!   keep the device pointer, the device id and a strong reference to the
//!   producer's managed tensor: there is no implicit host copy. Other device
//!   types are refused with a clear error. A non-`None` `stream` is refused on
//!   the CPU (`BufferError`); on a device it is accepted for protocol
//!   compatibility, but Telvax never synchronises the buffer itself.

use std::ffi::{c_int, c_void};
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::{
    DataType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use pyo3::exceptions::PyBufferError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};
use pyo3::{ffi, Py};

use telvax_runtime::TensorVal;

use crate::tensor::{Tensor, data_pointer};
use crate::{TelvaxError, runtime_err};

/// `kDLCPU` from `dlpack.h`.
pub(crate) const K_DL_CPU: c_int = 1;
/// `kDLGPU` (legacy) and `kDLCUDA` (DLPack 1.0) from `dlpack.h`: both CUDA.
pub(crate) const K_DL_GPU: c_int = 2;
pub(crate) const K_DL_CUDA: c_int = 13;
/// `kDLInt`, `kDLUInt` and `kDLFloat` from `dlpack.h`.
pub(crate) const K_DL_INT: u8 = 0;
pub(crate) const K_DL_UINT: u8 = 1;
pub(crate) const K_DL_FLOAT: u8 = 2;

// The structs below mirror dlpack.h (DLPack 1.x, legacy DLManagedTensor). They
// must stay `#[repr(C)]` and use C ABI function pointers: foreign frameworks
// reach them through a capsule whose name is only a hint.

#[repr(C)]
#[derive(Clone, Copy)]
struct DLDevice {
    device_type: c_int,
    device_id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: c_int,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

type DlpackDeleter = Option<unsafe extern "C" fn(*mut DLManagedTensor)>;

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: DlpackDeleter,
}

/// `DLManagedTensorVersioned` from DLPack 1.x: the flags carry writability,
/// which legacy capsules cannot express.
#[repr(C)]
#[derive(Clone, Copy)]
struct DLPackVersion {
    major: u32,
    minor: u32,
}

type VersionedDeleter = Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>;

#[repr(C)]
struct DLManagedTensorVersioned {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: VersionedDeleter,
    flags: u64,
    dl_tensor: DLTensor,
}

/// `DLPACK_FLAG_BITMASK_READ_ONLY` and `DLPACK_FLAG_BITMASK_IS_COPIED`.
const DLPACK_FLAG_READ_ONLY: u64 = 1 << 0;
const DLPACK_FLAG_IS_COPIED: u64 = 1 << 1;

/// Keeps whatever backs an exported capsule alive. Host tensors keep their
/// `TensorVal`; device tensors keep a strong Python reference to the object
/// that owns the device memory (and calls the producer's deleter on drop).
#[allow(dead_code)] // the fields are kept alive solely by being dropped with the capsule
pub(crate) enum ExportOwner {
    Host(Arc<TensorVal>),
    Device(Py<PyAny>),
}

/// What we allocate for an exported legacy capsule: the C struct plus
/// everything its pointers refer to. `managed` must stay first so the raw
/// capsule pointer is also a valid `*mut Export`.
#[repr(C)]
struct Export {
    managed: DLManagedTensor,
    // Keeps the buffer (and every other reference the tensor holds) alive.
    _owner: ExportOwner,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

/// What we allocate for an exported versioned capsule.
#[repr(C)]
struct ExportVersioned {
    managed: DLManagedTensorVersioned,
    _owner: ExportOwner,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

/// Called by a foreign consumer when it is done with an exported capsule, and
/// by the capsule destructor when nobody consumed it. Never both.
unsafe extern "C" fn export_deleter(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` came from `Box::into_raw` of an `Export` with `managed`
    // first. The DLPack protocol calls the deleter exactly once. A device
    // export holds a `Py<PyAny>`, so acquire the GIL before dropping it: the
    // consumer may call us from a thread that has none.
    Python::attach(|_| drop(unsafe { Box::from_raw(ptr as *mut Export) }));
}

/// Versioned counterpart of `export_deleter`.
unsafe extern "C" fn export_deleter_versioned(ptr: *mut DLManagedTensorVersioned) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` came from `Box::into_raw` of an `ExportVersioned` with
    // `managed` first. The DLPack protocol calls the deleter exactly once.
    Python::attach(|_| drop(unsafe { Box::from_raw(ptr as *mut ExportVersioned) }));
}

/// CPython calls this when an unconsumed capsule is collected. A consumer that
/// took ownership renamed it to `used_dltensor*`; then the capsule is no longer
/// valid under its exported name and the consumer owes the deleter call instead.
unsafe extern "C" fn capsule_destructor(capsule: *mut ffi::PyObject) {
    if unsafe { ffi::PyCapsule_IsValid(capsule, c"dltensor_versioned".as_ptr()) } != 0 {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, c"dltensor_versioned".as_ptr()) }
            as *mut DLManagedTensorVersioned;
        // SAFETY: we created this capsule, so its pointer is a boxed
        // `ExportVersioned`.
        unsafe { call_versioned_deleter(ptr) };
    } else if unsafe { ffi::PyCapsule_IsValid(capsule, c"dltensor".as_ptr()) } != 0 {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr()) } as *mut DLManagedTensor;
        // SAFETY: we created this capsule, so its pointer is a boxed `Export`.
        unsafe { call_legacy_deleter(ptr) };
    }
    // Looking up a name that no longer matches can set a Python error; a
    // destructor must not leave one pending.
    unsafe { ffi::PyErr_Clear() };
}

/// Calls a producer's deleter, if any, on a non-null managed tensor.
unsafe fn call_legacy_deleter(ptr: *mut DLManagedTensor) {
    // SAFETY: the caller only passes pointers from capsules we created.
    if !ptr.is_null() && let Some(deleter) = unsafe { (*ptr).deleter } {
        unsafe { deleter(ptr) };
    }
}

unsafe fn call_versioned_deleter(ptr: *mut DLManagedTensorVersioned) {
    // SAFETY: the caller only passes pointers from capsules we created.
    if !ptr.is_null() && let Some(deleter) = unsafe { (*ptr).deleter } {
        unsafe { deleter(ptr) };
    }
}

fn dl_dtype(dt: &DataType) -> PyResult<DLDataType> {
    let (code, bits) = match dt {
        DataType::Float32 => (K_DL_FLOAT, 32),
        DataType::Float64 => (K_DL_FLOAT, 64),
        DataType::Int8 => (K_DL_INT, 8),
        DataType::Int16 => (K_DL_INT, 16),
        DataType::Int32 => (K_DL_INT, 32),
        DataType::Int64 => (K_DL_INT, 64),
        DataType::UInt8 => (K_DL_UINT, 8),
        DataType::UInt16 => (K_DL_UINT, 16),
        DataType::UInt32 => (K_DL_UINT, 32),
        DataType::UInt64 => (K_DL_UINT, 64),
        other => return Err(TelvaxError::new_err(format!("tensors of {other} cannot be exported through DLPack"))),
    };
    Ok(DLDataType { code, bits, lanes: 1 })
}

/// DLPack dtype of a `__cuda_array_interface__` `typestr`. Only the numeric
/// types Telvax can pass by pointer are accepted; complex and half types would
/// have no matching Arrow buffer and are refused before a capsule is built.
fn dl_dtype_from_typestr(typestr: &str) -> PyResult<DLDataType> {
    let (code, bits) = match typestr {
        "<f4" => (K_DL_FLOAT, 32),
        "<f8" => (K_DL_FLOAT, 64),
        "|i1" => (K_DL_INT, 8),
        "<i2" => (K_DL_INT, 16),
        "<i4" => (K_DL_INT, 32),
        "<i8" => (K_DL_INT, 64),
        "|u1" => (K_DL_UINT, 8),
        "<u2" => (K_DL_UINT, 16),
        "<u4" => (K_DL_UINT, 32),
        "<u8" => (K_DL_UINT, 64),
        other => return Err(TelvaxError::new_err(format!("device tensors of type {other} cannot be exported through DLPack"))),
    };
    Ok(DLDataType { code, bits, lanes: 1 })
}

fn arrow_dtype(dt: DLDataType) -> PyResult<(DataType, usize)> {
    if dt.lanes != 1 {
        return Err(TelvaxError::new_err("vector DLPack dtypes (lanes != 1) are not supported"));
    }
    let dtype = match (dt.code, dt.bits) {
        (K_DL_FLOAT, 32) => (DataType::Float32, 4),
        (K_DL_FLOAT, 64) => (DataType::Float64, 8),
        (K_DL_INT, 8) => (DataType::Int8, 1),
        (K_DL_INT, 16) => (DataType::Int16, 2),
        (K_DL_INT, 32) => (DataType::Int32, 4),
        (K_DL_INT, 64) => (DataType::Int64, 8),
        (K_DL_UINT, 8) => (DataType::UInt8, 1),
        (K_DL_UINT, 16) => (DataType::UInt16, 2),
        (K_DL_UINT, 32) => (DataType::UInt32, 4),
        (K_DL_UINT, 64) => (DataType::UInt64, 8),
        (code, bits) => return Err(TelvaxError::new_err(format!("unsupported DLPack dtype (code {code}, {bits} bits)"))),
    };
    Ok(dtype)
}

/// C-contiguous strides in elements, as the DLPack spec requires.
fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1i64;
    for &dim in shape.iter().rev() {
        strides.push(stride);
        stride = stride.saturating_mul(dim);
    }
    strides.reverse();
    strides
}

/// Allocates the capsule's C struct together with the shape, the strides and
/// the owner its pointers refer to. `managed` stays first in both structs so
/// the raw capsule pointer is also a valid pointer to the whole allocation.
fn make_capsule<'py>(
    py: Python<'py>,
    dl_tensor: DLTensor,
    shape: Vec<i64>,
    owner: ExportOwner,
    versioned: bool,
    flags: u64,
) -> PyResult<Bound<'py, PyCapsule>> {
    let strides = contiguous_strides(&shape);
    if versioned {
        let mut export = Box::new(ExportVersioned {
            managed: DLManagedTensorVersioned {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(export_deleter_versioned),
                flags,
                dl_tensor,
            },
            _owner: owner,
            shape,
            strides,
        });
        export.managed.dl_tensor.shape = export.shape.as_mut_ptr();
        export.managed.dl_tensor.strides = export.strides.as_mut_ptr();
        let raw = Box::into_raw(export);
        // SAFETY: `raw` is a live, aligned boxed `ExportVersioned`; its first
        // field is the C struct the capsule advertises and its destructor frees it.
        unsafe {
            let managed = std::ptr::addr_of_mut!((*raw).managed).cast::<c_void>();
            PyCapsule::new_with_pointer_and_destructor(
                py,
                NonNull::new(managed).expect("boxed ExportVersioned is non-null"),
                c"dltensor_versioned",
                Some(capsule_destructor),
            )
        }
    } else {
        let mut export = Box::new(Export {
            managed: DLManagedTensor {
                dl_tensor,
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(export_deleter),
            },
            _owner: owner,
            shape,
            strides,
        });
        export.managed.dl_tensor.shape = export.shape.as_mut_ptr();
        export.managed.dl_tensor.strides = export.strides.as_mut_ptr();
        let raw = Box::into_raw(export);
        // SAFETY: `raw` is a live, aligned boxed `Export`; its first field is the
        // `DLManagedTensor` the capsule advertises, and its destructor frees it.
        unsafe {
            let managed = std::ptr::addr_of_mut!((*raw).managed).cast::<c_void>();
            PyCapsule::new_with_pointer_and_destructor(
                py,
                NonNull::new(managed).expect("boxed Export is non-null"),
                c"dltensor",
                Some(capsule_destructor),
            )
        }
    }
}

/// A DLPack capsule over the tensor's own buffer, with no copy unless the
/// consumer asked for one. Versioned capsules are the default because legacy
/// `dltensor` capsules cannot carry a writable flag.
pub fn export<'py>(py: Python<'py>, tensor: &Tensor, versioned: bool, copy: bool) -> PyResult<Bound<'py, PyCapsule>> {
    let owner = if copy {
        let array = owned_copy(&tensor.inner.array);
        Arc::new(TensorVal::from_array(tensor.inner.shape.clone(), array).map_err(runtime_err)?)
    } else {
        tensor.inner.clone()
    };
    let shape: Vec<i64> = owner.shape.iter().map(|&d| d as i64).collect();
    let n: usize = owner.shape.iter().product();
    let data = if n == 0 {
        std::ptr::null_mut()
    } else {
        data_pointer(&owner.array)? as *mut c_void
    };
    let dl_tensor = DLTensor {
        data,
        device: DLDevice { device_type: K_DL_CPU, device_id: 0 },
        ndim: shape.len() as c_int,
        dtype: dl_dtype(owner.array.data_type())?,
        shape: std::ptr::null_mut(),
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    };
    make_capsule(py, dl_tensor, shape, ExportOwner::Host(owner), versioned, if copy { DLPACK_FLAG_IS_COPIED } else { 0 })
}

/// A DLPack capsule over a device buffer, exported by `DeviceTensor.__dlpack__`.
/// The capsule holds a strong reference to the device owner, so the device
/// memory lives until the consumer adopts the capsule and calls our deleter.
pub fn export_device<'py>(
    py: Python<'py>,
    device: &crate::cuda::DeviceTensor,
    versioned: bool,
    copy: bool,
) -> PyResult<Bound<'py, PyCapsule>> {
    if copy {
        return Err(TelvaxError::new_err(
            "a DeviceTensor cannot make a device copy for DLPack; pass copy=False to share its buffer",
        ));
    }
    let shape: Vec<i64> = device.shape.iter().map(|&d| d as i64).collect();
    let n: usize = device.shape.iter().product();
    let data = if n == 0 {
        std::ptr::null_mut()
    } else {
        device.ptr as *mut c_void
    };
    let dl_tensor = DLTensor {
        data,
        device: DLDevice { device_type: device.device_type, device_id: device.device_id },
        ndim: shape.len() as c_int,
        dtype: dl_dtype_from_typestr(&device.typestr)?,
        shape: std::ptr::null_mut(),
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    };
    let flags = if device.readonly { DLPACK_FLAG_READ_ONLY } else { 0 };
    make_capsule(py, dl_tensor, shape, ExportOwner::Device(device.owner_ref(py)), versioned, flags)
}

/// The object on the other side of an imported capsule. It owns the producer's
/// managed tensor and calls its deleter when the Arrow buffer is released.
enum ForeignTensor {
    Legacy { managed: *mut DLManagedTensor, _capsule: Py<PyCapsule> },
    Versioned { managed: *mut DLManagedTensorVersioned, _capsule: Py<PyCapsule> },
}

// SAFETY: the pointer is only dereferenced inside `Drop`, under the GIL, and
// the deleter is documented as callable from any thread.
unsafe impl Send for ForeignTensor {}
unsafe impl Sync for ForeignTensor {}

impl Drop for ForeignTensor {
    fn drop(&mut self) {
        // A producer's deleter often decrefs Python objects. During interpreter
        // teardown that is impossible, and NumPy's own deleter simply leaks in
        // that case; do the same instead of panicking in a `Drop`.
        if unsafe { ffi::Py_IsInitialized() } == 0 {
            return;
        }
        // The producer's deleter may touch Python objects, so it needs the GIL
        // even when the last Arrow reference is released off-thread.
        Python::attach(|_| {
            // SAFETY: the DLPack consumer owns the managed tensor until it
            // calls the deleter, which happens exactly once here. The capsule
            // was renamed, so the producer's own destructor will not do it.
            unsafe {
                match *self {
                    Self::Legacy { managed: ptr, .. } => call_legacy_deleter(ptr),
                    Self::Versioned { managed: ptr, .. } => call_versioned_deleter(ptr),
                }
            }
        });
    }
}

macro_rules! typed_from_buffer {
    ($arr:ident, $t:ty, $buffer:expr, $n:expr) => {
        Arc::new($arr::new(ScalarBuffer::<$t>::new($buffer, 0, $n), None)) as ArrayRef
    };
}

macro_rules! copy_typed {
    ($arr:expr, $pt:ty, $ctor:ident) => {
        Arc::new($ctor::from($arr.as_primitive::<$pt>().values().to_vec())) as ArrayRef
    };
}

fn owned_copy(array: &ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::Float32 => copy_typed!(array, Float32Type, Float32Array),
        DataType::Float64 => copy_typed!(array, Float64Type, Float64Array),
        DataType::Int8 => copy_typed!(array, Int8Type, Int8Array),
        DataType::Int16 => copy_typed!(array, Int16Type, Int16Array),
        DataType::Int32 => copy_typed!(array, Int32Type, Int32Array),
        DataType::Int64 => copy_typed!(array, Int64Type, Int64Array),
        DataType::UInt8 => copy_typed!(array, UInt8Type, UInt8Array),
        DataType::UInt16 => copy_typed!(array, UInt16Type, UInt16Array),
        DataType::UInt32 => copy_typed!(array, UInt32Type, UInt32Array),
        DataType::UInt64 => copy_typed!(array, UInt64Type, UInt64Array),
        other => unreachable!("validated DLPack dtype {other}"),
    }
}

/// Everything Telvax needs from a producer's capsule, read and validated
/// before we take ownership of it.
struct ImportMeta {
    versioned: bool,
    managed: usize,
    device_type: c_int,
    device_id: c_int,
    shape: Vec<usize>,
    dtype: DataType,
    width: usize,
    address: usize,
    n: usize,
    readonly: bool,
}

impl ForeignTensor {
    fn new(meta: &ImportMeta, capsule: Py<PyCapsule>) -> Self {
        if meta.versioned {
            Self::Versioned { managed: meta.managed as *mut DLManagedTensorVersioned, _capsule: capsule }
        } else {
            Self::Legacy { managed: meta.managed as *mut DLManagedTensor, _capsule: capsule }
        }
    }
}

/// A strong Python reference to a producer's managed tensor. A `DeviceTensor`
/// keeps one as its owner; when the last reference goes away the `Drop` of
/// `ForeignTensor` calls the producer's deleter exactly once.
#[pyclass(module = "telvax", name = "_DlpackOwner", frozen)]
pub(crate) struct DlpackOwner {
    #[allow(dead_code)] // dropped with the owner, which calls the producer's deleter
    inner: AssertUnwindSafe<ForeignTensor>,
}

// SAFETY: `ForeignTensor` is Send; pyo3 needs this to put the owner in a
// Python object that can travel between threads.
unsafe impl Send for DlpackOwner {}

fn get_capsule<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyCapsule>> {
    match obj.cast::<PyCapsule>() {
        Ok(c) => Ok(c.clone()),
        Err(_) => {
            let exported = obj.call_method0("__dlpack__")?;
            Ok(exported
                .cast::<PyCapsule>()
                .map_err(|_| TelvaxError::new_err("__dlpack__() did not return a PyCapsule"))?
                .clone())
        }
    }
}

fn read_meta<'py>(obj: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyCapsule>, ImportMeta)> {
    let capsule = get_capsule(obj)?;
    let versioned = capsule.is_valid_checked(Some(c"dltensor_versioned"));
    let legacy = capsule.is_valid_checked(Some(c"dltensor"));
    if !versioned && !legacy {
        return Err(TelvaxError::new_err(
            "expected a DLPack capsule named `dltensor` or `dltensor_versioned`",
        ));
    }
    let managed_ptr = capsule
        .pointer_checked(if versioned { Some(c"dltensor_versioned") } else { Some(c"dltensor") })?
        .as_ptr();
    if managed_ptr.is_null() {
        return Err(TelvaxError::new_err("null DLPack tensor"));
    }

    // Read and validate everything before taking ownership of the tensor.
    // `strides` are in elements, as the DLPack spec requires.
    let (device_type, device_id, shape, dtype, width, address, n, readonly) = unsafe {
        let managed = managed_ptr as *mut DLManagedTensorVersioned;
        let t: &DLTensor = if versioned {
            if (*managed).version.major != 1 {
                return Err(TelvaxError::new_err(format!(
                    "unsupported DLPack version {}.{} (expected major 1)",
                    (*managed).version.major, (*managed).version.minor
                )));
            }
            &(*managed).dl_tensor
        } else {
            &(*(managed_ptr as *mut DLManagedTensor)).dl_tensor
        };
        let device_type = t.device.device_type;
        let device_id = t.device.device_id;
        if !matches!(device_type, K_DL_CPU | K_DL_GPU | K_DL_CUDA) {
            return Err(TelvaxError::new_err(format!(
                "DLPack device type {device_type} is not CPU or CUDA; Telvax cannot adopt it without a host copy"
            )));
        }
        if device_id < 0 {
            return Err(TelvaxError::new_err(format!("invalid DLPack device id {device_id}")));
        }
        if t.ndim < 0 || t.ndim as usize > 32 {
            return Err(TelvaxError::new_err(format!("unsupported DLPack rank {}", t.ndim)));
        }
        let rank = t.ndim as usize;
        if rank > 0 && (t.shape.is_null() || t.strides.is_null()) {
            return Err(TelvaxError::new_err("DLPack tensor has no shape or strides"));
        }
        let shape: Vec<usize> = (0..rank)
            .map(|i| {
                let dim = *t.shape.add(i);
                if dim < 0 {
                    return Err(TelvaxError::new_err("DLPack tensor has a negative dimension"));
                }
                Ok(dim as usize)
            })
            .collect::<PyResult<_>>()?;
        let n: usize = shape.iter().product();
        if n > 0 && !t.strides.is_null() {
            let mut expected = 1i64;
            for i in (0..rank).rev() {
                let got = *t.strides.add(i);
                if got != expected && shape[i] > 1 {
                    return Err(TelvaxError::new_err(
                        "only C-contiguous DLPack tensors can be shared; call `.copy()` first",
                    ));
                }
                expected = expected.saturating_mul(shape[i] as i64);
            }
        }
        let (dtype, width) = arrow_dtype(t.dtype)?;
        let address = (t.data as usize).saturating_add(t.byte_offset as usize);
        if n > 0 && address == 0 {
            return Err(TelvaxError::new_err("null data pointer in DLPack tensor"));
        }
        if !address.is_multiple_of(width) {
            return Err(TelvaxError::new_err("the DLPack buffer is not aligned for its element type"));
        }
        let readonly = versioned && ((*managed).flags & DLPACK_FLAG_READ_ONLY) != 0;
        (device_type, device_id, shape, dtype, width, address, n, readonly)
    };
    Ok((
        capsule,
        ImportMeta {
            versioned,
            managed: managed_ptr as usize,
            device_type,
            device_id,
            shape,
            dtype,
            width,
            address,
            n,
            readonly,
        },
    ))
}

/// The exact `used_` name matters: a producer only skips its own destructor
/// when the capsule was renamed to a name it recognises. If the rename fails
/// we leave the capsule untouched and the producer frees it itself.
fn take_ownership(py: Python<'_>, meta: &ImportMeta, capsule: &Bound<'_, PyCapsule>) -> PyResult<()> {
    let used_name = if meta.versioned { c"used_dltensor_versioned" } else { c"used_dltensor" };
    if unsafe { ffi::PyCapsule_SetName(capsule.as_ptr(), used_name.as_ptr()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(())
}

fn import_cpu(py: Python<'_>, capsule: Bound<'_, PyCapsule>, meta: ImportMeta, copy: bool) -> PyResult<Tensor> {
    take_ownership(py, &meta, &capsule)?;
    let owner = Arc::new(AssertUnwindSafe(ForeignTensor::new(&meta, capsule.unbind())));
    let ImportMeta { shape, dtype, width, address, n, .. } = meta;

    let array: ArrayRef = if n == 0 {
        Arc::new(Float32Array::from(Vec::<f32>::new()))
    } else {
        let nn = NonNull::new(address as *mut u8).ok_or_else(|| TelvaxError::new_err("null data pointer"))?;
        // SAFETY: the DLPack contract guarantees `n * width` readable bytes at
        // `address`, and the owner keeps the producer's buffer alive until the
        // last reference to this Arrow array is gone.
        let buffer = unsafe { Buffer::from_custom_allocation(nn, n * width, owner) };
        match dtype {
            DataType::Float32 => typed_from_buffer!(Float32Array, f32, buffer, n),
            DataType::Float64 => typed_from_buffer!(Float64Array, f64, buffer, n),
            DataType::Int8 => typed_from_buffer!(Int8Array, i8, buffer, n),
            DataType::Int16 => typed_from_buffer!(Int16Array, i16, buffer, n),
            DataType::Int32 => typed_from_buffer!(Int32Array, i32, buffer, n),
            DataType::Int64 => typed_from_buffer!(Int64Array, i64, buffer, n),
            DataType::UInt8 => typed_from_buffer!(UInt8Array, u8, buffer, n),
            DataType::UInt16 => typed_from_buffer!(UInt16Array, u16, buffer, n),
            DataType::UInt32 => typed_from_buffer!(UInt32Array, u32, buffer, n),
            DataType::UInt64 => typed_from_buffer!(UInt64Array, u64, buffer, n),
            other => return Err(TelvaxError::new_err(format!("unsupported DLPack dtype {other}"))),
        }
    };
    let array = if copy { owned_copy(&array) } else { array };
    Ok(Tensor {
        inner: Arc::new(TensorVal::from_array(shape, array).map_err(runtime_err)?),
    })
}

/// A CUDA capsule becomes a `DeviceTensor`: the device pointer is kept as-is,
/// and the producer's managed tensor becomes the owner's strong reference. No
/// host buffer is ever allocated on this path.
fn import_device(py: Python<'_>, capsule: Bound<'_, PyCapsule>, meta: ImportMeta, copy: bool) -> PyResult<Py<PyAny>> {
    if copy {
        return Err(TelvaxError::new_err(
            "copy=True cannot import a device DLPack capsule: Telvax never copies device memory to the host",
        ));
    }
    take_ownership(py, &meta, &capsule)?;
    let owner = Py::new(
        py,
        DlpackOwner {
            inner: AssertUnwindSafe(ForeignTensor::new(&meta, capsule.unbind())),
        },
    )?
    .into_any();
    let typestr = crate::tensor::typestr(&meta.dtype)?;
    let device = crate::cuda::DeviceTensor::from_dlpack_import(
        meta.address,
        meta.shape,
        typestr,
        K_DL_GPU, // the legacy CUDA value is accepted by every current DLPack consumer
        meta.device_id,
        meta.readonly,
        owner,
    );
    Ok(Py::new(py, device)?.into_any())
}

/// Imports a DLPack capsule or any object exporting one. CPU tensors are
/// adopted as `Tensor`s, CUDA tensors as `DeviceTensor`s; both are zero-copy.
pub fn import_any(py: Python<'_>, obj: &Bound<'_, PyAny>, copy: bool) -> PyResult<Py<PyAny>> {
    let (capsule, meta) = read_meta(obj)?;
    match meta.device_type {
        K_DL_CPU => Ok(Py::new(py, import_cpu(py, capsule, meta, copy)?)?.into_any()),
        K_DL_GPU | K_DL_CUDA => import_device(py, capsule, meta, copy),
        other => Err(TelvaxError::new_err(format!(
            "DLPack device type {other} is not CPU or CUDA; Telvax cannot adopt it without a host copy"
        ))),
    }
}

/// `stream` is `None` for CPU producers; anything else would need a GPU queue.
pub fn check_stream(stream: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if stream.is_some_and(|s| !s.is_none()) {
        return Err(PyBufferError::new_err("CPU tensors cannot export a DLPack capsule with a stream; pass stream=None"));
    }
    Ok(())
}

/// `(1, 0)`: `kDLCPU`, device 0. Exposed as `__dlpack_device__` so consumers
/// can check the device before asking for a capsule.
pub fn device(py: Python<'_>) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, [K_DL_CPU, 0])
}

/// `(2, id)`: `kDLGPU` and the device id from the producer's capsule. This is
/// the alias CUDA consumers understand on both the legacy and versioned paths;
/// they match it to the device value in our exported capsule.
pub fn device_gpu(py: Python<'_>, device_id: i32) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, [K_DL_GPU, device_id])
}

/// `copy=None` (the default) and `copy=False` both mean zero-copy; `True` copies.
pub fn copy_flag(copy: Option<bool>) -> bool {
    copy.unwrap_or(false)
}
