//! DLPack: the zero-copy exchange protocol spoken by NumPy, PyTorch and JAX.
//!
//! The capsule handed out by `Tensor.__dlpack__` holds a `DLManagedTensor` whose
//! `data` points straight at the Arrow buffer. No framework converts through
//! NumPy on the way in or out any more.
//!
//! # Lifetime and mutability
//!
//! * Export (`__dlpack__`) keeps the Arrow array alive with an owner stored in
//!   the capsule's Rust allocation. The producer's capsule destructor frees it
//!   only while the capsule is still named `dltensor`. A consumer that adopts
//!   the buffer renames the capsule to `used_dltensor` and calls the deleter
//!   itself; the two paths are exclusive, so the memory is freed exactly once.
//! * Import (`from_dlpack`) renames the producer's capsule to `used_dltensor`
//!   and keeps a strong reference to it. The producer's destructor therefore
//!   does nothing; the imported Arrow buffer calls the producer's `deleter`
//!   when the last Telvax reference goes away. If the producer drops the
//!   capsule (or the Python object it came from) right after the import, the
//!   buffer is still valid: the deleter holds the producer's own reference.
//! * Both directions are writable: there is one buffer, not two. A write from
//!   either side is immediately visible on the other. A read-only producer is
//!   not advertised as such (Telvax has no read-only tensor type), so do not
//!   write through an imported DLPack capsule whose producer says it is
//!   read-only.
//! * Only CPU tensors are imported (device type `kDLCPU`). CUDA capsules are
//!   refused with a clear error rather than copied to the host silently.
//!   DLPack streams are not supported on the CPU; a non-`None` `stream` raises
//!   `BufferError`.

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
const K_DL_CPU: c_int = 1;
/// `kDLInt`, `kDLUInt` and `kDLFloat` from `dlpack.h`.
const K_DL_INT: u8 = 0;
const K_DL_UINT: u8 = 1;
const K_DL_FLOAT: u8 = 2;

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

/// What we allocate for an exported capsule: the C struct plus everything its
/// pointers refer to. `managed` must stay first so the raw capsule pointer is
/// also a valid `*mut Export`.
#[repr(C)]
struct Export {
    managed: DLManagedTensor,
    // Keeps the Arrow buffer (and every other reference the tensor holds) alive.
    _owner: Arc<TensorVal>,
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
    // first. The DLPack protocol calls the deleter exactly once.
    drop(unsafe { Box::from_raw(ptr as *mut Export) });
}

/// CPython calls this when an unconsumed capsule is collected. A consumer that
/// took ownership renamed it to `used_dltensor`; then the capsule is no longer
/// valid under `dltensor` and the consumer owes the deleter call instead.
unsafe extern "C" fn capsule_destructor(capsule: *mut ffi::PyObject) {
    if unsafe { ffi::PyCapsule_IsValid(capsule, c"dltensor".as_ptr()) } != 0 {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr()) } as *mut DLManagedTensor;
        if !ptr.is_null() {
            // SAFETY: we created this capsule, so its pointer is a boxed `Export`.
            unsafe {
                if let Some(deleter) = (*ptr).deleter {
                    deleter(ptr);
                }
            }
        }
    }
    // Looking up a name that no longer matches can set a Python error; a
    // destructor must not leave one pending.
    unsafe { ffi::PyErr_Clear() };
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

/// A `dltensor` capsule over the tensor's own buffer, with no copy.
pub fn export<'py>(py: Python<'py>, tensor: &Tensor) -> PyResult<Bound<'py, PyCapsule>> {
    let shape: Vec<i64> = tensor.inner.shape.iter().map(|&d| d as i64).collect();
    let n: usize = tensor.inner.shape.iter().product();
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1i64;
    for &dim in shape.iter().rev() {
        strides.push(stride);
        stride = stride.saturating_mul(dim);
    }
    strides.reverse();
    let data = if n == 0 {
        std::ptr::null_mut()
    } else {
        data_pointer(&tensor.inner.array)? as *mut c_void
    };
    let mut export = Box::new(Export {
        managed: DLManagedTensor {
            dl_tensor: DLTensor {
                data,
                device: DLDevice { device_type: K_DL_CPU, device_id: 0 },
                ndim: shape.len() as c_int,
                dtype: dl_dtype(tensor.inner.array.data_type())?,
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(export_deleter),
        },
        _owner: tensor.inner.clone(),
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

/// The object on the other side of an imported capsule. It owns the producer's
/// `DLManagedTensor` and calls its deleter when the Arrow buffer is released.
struct ForeignTensor {
    managed: *mut DLManagedTensor,
    // Keep the capsule itself alive. After the rename its destructor is a
    // no-op, so only `drop` below calls the producer's deleter.
    _capsule: Py<PyCapsule>,
}

// SAFETY: the pointer is only dereferenced inside `Drop`, under the GIL, and
// the deleter is documented as callable from any thread.
unsafe impl Send for ForeignTensor {}
unsafe impl Sync for ForeignTensor {}

impl Drop for ForeignTensor {
    fn drop(&mut self) {
        // The producer's deleter may touch Python objects, so it needs the GIL
        // even when the last Arrow reference is released off-thread.
        Python::attach(|_| {
            if !self.managed.is_null() {
                // SAFETY: the DLPack consumer owns this tensor until it calls
                // the deleter, which happens exactly once here.
                unsafe {
                    if let Some(deleter) = (*self.managed).deleter {
                        deleter(self.managed);
                    }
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

/// Imports a `dltensor` capsule (or an object with `__dlpack__()`) without
/// copying. `copy=True` makes a private copy instead; the producer's buffer is
/// released immediately in that case.
pub fn import(py: Python<'_>, obj: &Bound<'_, PyAny>, copy: bool) -> PyResult<Tensor> {
    let capsule: Bound<'_, PyCapsule> = match obj.cast::<PyCapsule>() {
        Ok(c) => c.clone(),
        Err(_) => obj
            .call_method0("__dlpack__")?
            .cast::<PyCapsule>()
            .map_err(|_| TelvaxError::new_err("__dlpack__() did not return a PyCapsule"))?
            .clone(),
    };
    if !capsule.is_valid_checked(Some(c"dltensor")) {
        return Err(TelvaxError::new_err("expected a DLPack capsule named `dltensor`"));
    }
    let ptr = capsule.pointer_checked(Some(c"dltensor"))?.as_ptr() as *mut DLManagedTensor;
    if ptr.is_null() {
        return Err(TelvaxError::new_err("null DLPack tensor"));
    }

    // Read and validate everything before taking ownership of the tensor.
    // `strides` are in elements, as the DLPack spec requires.
    let (shape, dtype, width, address, n) = unsafe {
        let t = &(*ptr).dl_tensor;
        if t.device.device_type != K_DL_CPU {
            return Err(TelvaxError::new_err(format!(
                "DLPack device type {} is not CPU; Telvax imports CPU DLPack capsules only (no implicit host copy)",
                t.device.device_type
            )));
        }
        if t.ndim < 0 || t.ndim as usize > 32 {
            return Err(TelvaxError::new_err(format!("unsupported DLPack rank {}", t.ndim)));
        }
        let rank = t.ndim as usize;
        if rank > 0 && (t.shape.is_null() || t.strides.is_null()) {
            return Err(TelvaxError::new_err("DLPack tensor has no shape or strides"));
        }
        let shape: Vec<usize> = (0..rank).map(|i| *t.shape.add(i) as usize).collect();
        let n: usize = shape.iter().product();
        if n > 0 && !t.strides.is_null() {
            let mut expected = 1i64;
            for i in (0..rank).rev() {
                let got = *t.strides.add(i);
                if got != expected && shape[i] > 1 {
                    return Err(TelvaxError::new_err("only C-contiguous DLPack tensors can be shared; call `.copy()` first"));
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
        (shape, dtype, width, address, n)
    };

    // Ownership of the `DLManagedTensor` moves from the capsule (which the
    // producer will no longer free) to `ForeignTensor` (which calls deleter).
    // If the rename fails we leave the capsule untouched and it frees itself.
    if unsafe { ffi::PyCapsule_SetName(capsule.as_ptr(), c"used_dltensor".as_ptr()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    let owner = Arc::new(AssertUnwindSafe(ForeignTensor {
        managed: ptr,
        _capsule: capsule.unbind(),
    }));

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

/// `copy=None` (the default) and `copy=False` both mean zero-copy; `True` copies.
pub fn copy_flag(copy: Option<bool>) -> bool {
    copy.unwrap_or(false)
}
