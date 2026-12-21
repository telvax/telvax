import ctypes
import gc
import pathlib
import time

import numpy as np
import pyarrow as pa
import pytest

import telvax

ROOT = pathlib.Path(__file__).resolve().parents[2]

_CAPI = ctypes.pythonapi
_CAPI.PyCapsule_GetName.restype = ctypes.c_char_p
_CAPI.PyCapsule_GetName.argtypes = [ctypes.py_object]
_CAPI.PyCapsule_GetPointer.restype = ctypes.c_void_p
_CAPI.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def capsule_data_ptr(capsule):
    """`DLTensor::data`, to check that no copy happened.

    A versioned capsule stores `DLTensor` after version/ctx/deleter/flags (32
    bytes); a legacy one stores it first.
    """
    name = _CAPI.PyCapsule_GetName(capsule)
    assert name in (b"dltensor", b"dltensor_versioned")
    ptr = _CAPI.PyCapsule_GetPointer(capsule, name)
    assert ptr, "the capsule has no tensor"
    if name == b"dltensor_versioned":
        ptr += 32
    return ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value


def torch_data_ptr(tensor):
    """PyTorch exposes `data_ptr` as a method on some builds, a field on others."""
    ptr = tensor.data_ptr
    return ptr() if callable(ptr) else ptr


PROGRAM = """
type Point:
    x: Float
    y: Float

type Order:
    id: Int
    tags: List[Text]
    at: Point

fn add(a: Int, b: Int) -> Int:
    a + b

fn scale(p: Point, k: Float) -> Point:
    Point(x: p.x * k, y: p.y * k)

fn describe(o: Order) -> Text:
    f"order {o.id} at ({o.at.x}, {o.at.y}) with {o.tags.len()} tags"

fn total(v: List[Int]) -> Int:
    var s = 0
    for x in v:
        s += x
    s

fn shout(s: Text) -> Text:
    std.text.uppercase(s)

fn nothing():
    pass

fn boom(d: Int) -> Int:
    10 / d

fn tsum(t: Tensor[f32, 4]) -> f32:
    std.tensor.sum(t)

fn double(t: Tensor[f32, 4]) -> Tensor[f32, 4]:
    std.tensor.scale(t, 2.0)

fn head(t: Tensor[Float, N]) -> Float:
    t[0]

fn mm(a: Tensor[f32, 2, 3], b: Tensor[f32, 3, 2]) -> Tensor[f32, 2, 2]:
    std.tensor.matmul(a, b)

type Row:
    id: Int
    score: f32
    name: Text

fn count(t: Table[Row]) -> u64:
    t.len()

fn mean_score(t: Table[Row]) -> f32:
    std.tensor.mean(t.score)

fn best(t: Table[Row]) -> Table[Row]:
    t |> std.table.sql("SELECT * FROM t WHERE score > 1.5 ORDER BY score DESC")
"""


@pytest.fixture(scope="module")
def prog():
    return telvax.compile(PROGRAM)


# ---- calling Telvax from Python -------------------------------------------------------------


def test_scalars_strings_and_unit(prog):
    assert prog.call("add", 2, 40) == 42
    assert prog.call("shout", "hi") == "HI"
    assert prog.call("nothing") is None
    assert prog.call("total", [1, 2, 3, 4]) == 10
    assert prog.call("total", (5, 6)) == 11
    assert "add" in prog.functions()


def test_structs_are_dicts(prog):
    assert prog.call("scale", {"x": 1.5, "y": -2.0}, 2.0) == {"x": 3.0, "y": -4.0}
    order = {"id": 7, "tags": ["a", "b"], "at": {"x": 1.0, "y": 2.0}}
    assert prog.call("describe", order) == "order 7 at (1.0, 2.0) with 2 tags"


def test_type_errors_are_reported(prog):
    with pytest.raises(telvax.TelvaxError, match="argument `a` of `add`"):
        prog.call("add", "x", 1)
    with pytest.raises(telvax.TelvaxError, match="takes 2 argument"):
        prog.call("add", 1)
    with pytest.raises(telvax.TelvaxError, match="no function"):
        prog.call("nope")
    with pytest.raises(telvax.TelvaxError, match="needs the field `y`"):
        prog.call("scale", {"x": 1.0}, 2.0)
    with pytest.raises(telvax.TelvaxError):
        prog.call("add", True, 1)  # bool is not an integer


def test_runtime_errors_become_exceptions(prog):
    with pytest.raises(telvax.TelvaxError, match="division by zero"):
        prog.call("boom", 0)


def test_compile_errors_carry_diagnostics():
    with pytest.raises(telvax.CompileError) as e:
        telvax.compile("""
fn f() -> i32:
    "oops"
""", name="bad.tvx")
    assert "bad.tvx:3" in str(e.value) and "expected `i32`, found `Text`" in str(e.value)


def test_rag_endpoint_and_status_errors():
    prog = telvax.load(str(ROOT / "examples" / "rag-service.tvx"))
    assert prog.endpoints() == ["handle_rag"]
    out = prog.endpoint("handle_rag", {"query": "tensor shapes", "top_k": 2})
    assert out["query"] == "tensor shapes" and "answer" in out
    with pytest.raises(telvax.StatusError, match="cannot be empty") as e:
        prog.endpoint("handle_rag", {"query": "", "top_k": 1})
    assert e.value.status == 400


# ---- tensors: NumPy, Arrow, PyTorch --------------------------------------------------------


def test_numpy_in_is_zero_copy(prog):
    a = np.array([1, 2, 3, 4], dtype=np.float32)
    t = telvax.tensor(a)
    assert t.data_ptr == a.__array_interface__["data"][0], "no copy on the way in"
    assert t.shape == (4,) and t.dtype == "float32"
    assert prog.call("tsum", a) == 10.0
    a[0] = 100.0  # visible through the shared buffer
    assert t.tolist()[0] == 100.0


def test_numpy_out_is_zero_copy(prog):
    t = prog.call("double", np.array([1, 2, 3, 4], dtype=np.float32))
    arr = np.asarray(t)
    assert arr.dtype == np.float32 and arr.tolist() == [2.0, 4.0, 6.0, 8.0]
    assert arr.__array_interface__["data"][0] == t.data_ptr, "no copy on the way out"
    assert arr.base is t or np.shares_memory(arr, arr)


def test_matrix_shapes(prog):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.ones((3, 2), dtype=np.float32)
    out = np.asarray(prog.call("mm", a, b))
    assert out.shape == (2, 2) and np.allclose(out, a @ b)
    with pytest.raises(telvax.TelvaxError, match="expected shape"):
        prog.call("mm", b, a)  # [3, 2] x [2, 3] has the wrong static shape


def test_dtype_conversion_copies_only_when_needed(prog):
    f64 = np.array([1, 2, 3, 4], dtype=np.float64)
    assert prog.call("tsum", f64) == 10.0  # f64 -> f32 parameter: converted
    assert prog.call("head", f64) == 1.0
    t = telvax.tensor(f64)
    assert t.data_ptr == f64.__array_interface__["data"][0]


def test_non_contiguous_arrays_are_rejected_not_copied_silently():
    a = np.arange(8, dtype=np.float32)[::2]
    with pytest.raises(telvax.TelvaxError, match="C-contiguous"):
        telvax.tensor(a)
    assert telvax.tensor(np.ascontiguousarray(a)).shape == (4,)


def test_pyarrow_round_trip_shares_buffers():
    arr = pa.array([1.0, 2.0, 3.0], pa.float32())
    t = telvax.Tensor.from_arrow(arr)
    assert t.data_ptr == arr.buffers()[1].address, "imported without copying"
    back = pa.array(t)
    assert back.to_pylist() == [1.0, 2.0, 3.0]
    assert back.buffers()[1].address == t.data_ptr, "exported without copying"


def test_polars_series_in_and_out(prog):
    import polars as pl

    s = pl.Series("x", [1.0, 2.0, 3.0, 4.0], dtype=pl.Float32)
    assert prog.call("tsum", s) == 10.0
    out = pl.Series(prog.call("double", s))
    assert out.to_list() == [2.0, 4.0, 6.0, 8.0]


def test_torch_tensors_share_memory_through_numpy(prog):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert prog.call("tsum", x.numpy()) == 10.0
    t = telvax.tensor(x.numpy())
    assert t.data_ptr == x.data_ptr(), "torch -> telvax without copying"
    y = torch.from_numpy(np.asarray(prog.call("double", x.numpy())))
    assert y.tolist() == [2.0, 4.0, 6.0, 8.0]


# ---- DLPack: NumPy, PyTorch and JAX ---------------------------------------------------------


def test_dlpack_export_is_zero_copy_for_numpy(prog):
    a = np.arange(1, 5, dtype=np.float32)
    t = telvax.tensor(a)
    cap = t.__dlpack__()
    assert capsule_data_ptr(cap) == a.__array_interface__["data"][0], "same buffer on the way out"
    assert t.__dlpack_device__() == (1, 0), "kDLCPU, device 0"
    back = np.from_dlpack(t)
    assert back.dtype == np.float32 and back.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert back.__array_interface__["data"][0] == t.data_ptr
    back[2] = 99.0
    assert t.tolist()[2] == 99.0 and a[2] == 99.0, "a write through the capsule is shared"
    del cap, back
    gc.collect()  # an unconsumed capsule frees its holder, not the tensor's buffer
    assert t.tolist() == [1.0, 2.0, 99.0, 4.0]
    assert prog.call("tsum", t) == 106.0


def test_dlpack_import_from_numpy_outlives_the_producer(prog):
    a = np.array([1, 2, 3, 4], dtype=np.float32)
    t = telvax.from_dlpack(a)
    assert t.shape == (4,) and t.dtype == "float32"
    assert t.data_ptr == a.ctypes.data, "no copy on the way in"
    a[0] = 42.0
    assert t.tolist()[0] == 42.0, "a write through the producer is shared"
    del a
    gc.collect()  # the capsule and the producer are gone; the deleter keeps the data alive
    assert t.tolist() == [42.0, 2.0, 3.0, 4.0]
    assert prog.call("tsum", t) == 51.0


def test_from_dlpack_accepts_a_capsule_and_can_copy():
    a = np.arange(5, dtype=np.float64)
    t = telvax.from_dlpack(a.__dlpack__())
    assert t.data_ptr == a.ctypes.data and t.dtype == "float64" and t.shape == (5,)
    owned = telvax.from_dlpack(a, copy=True)
    assert owned.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert owned.data_ptr != a.ctypes.data, "copy=True makes a private buffer"
    a[0] = 9.0
    assert owned.tolist()[0] == 0.0


def test_dlpack_round_trip_with_torch(prog):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    t = telvax.from_dlpack(x)
    assert t.data_ptr == torch_data_ptr(x), "torch -> Telvax without going through NumPy"
    assert t.shape == (4,) and t.dtype == "float32"
    assert prog.call("tsum", x) == 10.0, "a torch tensor is a first-class function argument"
    y = torch.from_dlpack(t)
    assert torch_data_ptr(y) == t.data_ptr, "Telvax -> torch without copying"
    assert y.tolist() == [1.0, 2.0, 3.0, 4.0]
    y[0] = 5.0
    assert t.tolist()[0] == 5.0 and x[0].item() == 5.0
    del y
    gc.collect()
    assert t.tolist()[0] == 5.0


def test_dlpack_round_trip_with_jax(prog):
    jnp = pytest.importorskip("jax.numpy")
    from jax.dlpack import from_dlpack as jax_from_dlpack

    a = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    src_ptr = np.asarray(a).__array_interface__["data"][0]
    t = telvax.from_dlpack(a)
    assert t.data_ptr == src_ptr, "jax -> Telvax without copying"
    assert t.shape == (4,) and t.dtype == "float32"
    assert prog.call("tsum", a) == 10.0
    back = jax_from_dlpack(t)
    assert np.asarray(back).__array_interface__["data"][0] == t.data_ptr, "Telvax -> jax without copying"
    assert np.asarray(back).tolist() == [1.0, 2.0, 3.0, 4.0]
    del a, back
    gc.collect()
    assert t.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_dlpack_refuses_non_contiguous_and_streams():
    a = np.arange(8, dtype=np.float32)[::2]
    with pytest.raises(telvax.TelvaxError, match="C-contiguous"):
        telvax.from_dlpack(a)
    t = telvax.tensor(np.ones(4, np.float32))
    with pytest.raises(BufferError, match="stream"):
        t.__dlpack__(stream=object())


def test_nested_lists_build_tensors():
    t = telvax.tensor([[1, 2, 3], [4, 5, 6]])
    assert t.shape == (2, 3) and t.dtype == "float32" and t.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with pytest.raises(telvax.TelvaxError, match="rectangular"):
        telvax.tensor([[1, 2], [3]])


# ---- tables ---------------------------------------------------------------------------------


def make_table():
    return pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int64()),
            "score": pa.array([1.0, 2.5, 3.5], pa.float32()),
            "name": ["ann", "bob", "cy"],
        }
    )


def test_pyarrow_tables_in_and_out(prog):
    table = make_table()
    assert prog.call("count", table) == 3
    assert prog.call("mean_score", table) == pytest.approx(7.0 / 3.0, rel=1e-6)
    top = prog.call("best", table)
    assert isinstance(top, telvax.Table) and len(top) == 2 and top.schema == "Row"
    assert top.columns == ["id", "score", "name"]
    assert pa.record_batch(top).to_pylist() == [
        {"id": 3, "score": 3.5, "name": "cy"},
        {"id": 2, "score": 2.5, "name": "bob"},
    ]
    assert top.to_pylist()[0]["name"] == "cy"


def test_table_columns_are_zero_copy_tensors(prog):
    table = make_table()
    t = telvax.table(table, "Row")
    col = t.column("score")
    assert isinstance(col, telvax.Tensor) and col.data_ptr == table.column("score").chunk(0).buffers()[1].address
    assert t.column("name") == ["ann", "bob", "cy"]


def test_nulls_are_optional_columns():
    src = """
type Reading:
    id: Int
    temp: f64?

fn temp_or(t: Table[Reading], i: Int) -> f64:
    t[i].temp.unwrap_or(-1.0)

fn warm(t: Table[Reading]) -> Table[Reading]:
    t |> std.table.sql("SELECT * FROM t WHERE temp > 20.0")
"""
    p = telvax.compile(src)
    table = pa.table({"id": pa.array([1, 2], pa.int64()), "temp": pa.array([21.5, None], pa.float64())})
    assert p.call("temp_or", table, 0) == 21.5
    assert p.call("temp_or", table, 1) == -1.0
    assert pa.record_batch(p.call("warm", table)).to_pylist() == [{"id": 1, "temp": 21.5}]
    assert telvax.table(table, "Reading").column("temp") == [21.5, None]


def test_dates_and_timestamps_are_arrow_temporal_types():
    import datetime as dt

    src = """
type Event:
    id: Int
    day: Date
    at: Timestamp

fn newest(t: Table[Event]) -> Table[Event]:
    t.sort_by_desc("at").head(1)

fn day_text(t: Table[Event]) -> Text:
    t[0].day
"""
    p = telvax.compile(src)
    table = pa.table(
        {
            "id": pa.array([1, 2], pa.int64()),
            "day": pa.array([dt.date(2026, 1, 15), dt.date(2026, 3, 2)], pa.date32()),
            "at": pa.array([dt.datetime(2026, 1, 15, 8, 30), dt.datetime(2026, 3, 2, 23, 59)], pa.timestamp("us", tz="UTC")),
        }
    )
    assert p.call("day_text", table) == "2026-01-15"
    out = pa.record_batch(p.call("newest", table))
    assert out.schema.field("day").type == pa.date32()
    assert out.schema.field("at").type == pa.timestamp("us", tz="UTC")
    assert out.to_pylist()[0]["day"] == dt.date(2026, 3, 2)


def test_polars_frames_are_tables(prog):
    import polars as pl

    df = pl.DataFrame({"id": [1, 2], "score": [1.0, 2.0], "name": ["a", "b"]}, schema_overrides={"score": pl.Float32})
    assert prog.call("count", df) == 2
    assert pl.DataFrame(prog.call("best", df)).shape == (1, 3)


def test_missing_columns_are_reported(prog):
    with pytest.raises(telvax.TelvaxError, match="no column `name`"):
        prog.call("count", pa.table({"id": [1], "score": pa.array([1.0], pa.float32())}))


# ---- GPU tensors ----------------------------------------------------------------------------


class FakeCudaArray:
    """Anything that implements `__cuda_array_interface__` (PyTorch, CuPy, Numba, ...)."""

    def __init__(self, ptr=0x7F0000001000, shape=(2, 3), typestr="<f4", strides=None, version=3, stream=1):
        self.__cuda_array_interface__ = {
            "version": version,
            "shape": shape,
            "typestr": typestr,
            "data": (ptr, False),
            "strides": strides,
            "stream": stream,
        }


def test_device_tensors_pass_by_pointer():
    src = FakeCudaArray()
    d = telvax.tensor(src)
    assert isinstance(d, telvax.DeviceTensor)
    assert d.device_ptr == 0x7F0000001000 and d.shape == (2, 3) and d.typestr == "<f4"
    assert d.is_contiguous and d.owner is src
    # Re-exported verbatim, so any other framework can adopt it with no copy.
    assert d.__cuda_array_interface__ == {**src.__cuda_array_interface__, "shape": (2, 3)}
    again = telvax.DeviceTensor.from_cuda(d)
    assert again.device_ptr == d.device_ptr


def test_device_tensor_validation():
    with pytest.raises(telvax.TelvaxError, match="too old"):
        telvax.tensor(FakeCudaArray(version=1))
    with pytest.raises(telvax.TelvaxError, match="null device pointer"):
        telvax.tensor(FakeCudaArray(ptr=0))
    with pytest.raises(telvax.TelvaxError, match="invalid typestr"):
        telvax.tensor(FakeCudaArray(typestr="float"))
    d = telvax.tensor(FakeCudaArray(strides=(4, 8)))
    assert not d.is_contiguous


def test_device_tensors_cannot_enter_cpu_functions(prog):
    with pytest.raises(telvax.TelvaxError, match="device \\(GPU\\) tensor"):
        prog.call("tsum", FakeCudaArray(shape=(4,)))


# ---- DLPack on device buffers ---------------------------------------------------------------


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


_FAKE_CAPSULE_KEEPALIVE = []
_CAPI.PyCapsule_New.restype = ctypes.py_object
_CAPI.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


def c_contiguous_strides(shape):
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return tuple(out)


def fake_device_capsule(device_type=13, device_id=1, dtype=(2, 32, 1), shape=(2, 3),
                        strides=None, ptr=0x1000, flags=0, name=b"dltensor_versioned"):
    """A real PyCapsule over a C struct with a device `DLTensor`, no GPU needed.

    The deleter is null, so the adopted capsule simply releases our own holder.
    """
    shape_buf = (ctypes.c_int64 * len(shape))(*shape)
    stride_values = c_contiguous_strides(shape) if strides is None else strides
    stride_buf = (ctypes.c_int64 * len(stride_values))(*stride_values)
    tensor = _DLTensor(
        data=ctypes.c_void_p(ptr),
        device=_DLDevice(device_type, device_id),
        ndim=len(shape),
        dtype=_DLDataType(*dtype),
        shape=shape_buf,
        strides=stride_buf,
        byte_offset=0,
    )
    managed = _DLManagedTensorVersioned(1, 0, None, None, flags, tensor)
    capsule = _CAPI.PyCapsule_New(
        ctypes.cast(ctypes.pointer(managed), ctypes.c_void_p).value, name, None
    )
    # The capsule only holds a raw pointer; keep the Python allocations alive.
    _FAKE_CAPSULE_KEEPALIVE.extend([managed, shape_buf, stride_buf])
    return capsule


def test_device_dlpack_capsule_import_is_zero_copy():
    cap = fake_device_capsule(ptr=0x1000, device_id=2, shape=(2, 3))
    d = telvax.from_dlpack(cap)
    assert isinstance(d, telvax.DeviceTensor), "a CUDA capsule stays on the device"
    assert d.device_ptr == 0x1000 and d.shape == (2, 3) and d.typestr == "<f4"
    assert d.device_id == 2 and d.dtype == "float32"
    assert d.__dlpack_device__() == (2, 2), "kDLGPU and the producer's device id"
    assert telvax.Tensor.from_dlpack(fake_device_capsule()).device_ptr == 0x1000

    # Re-export: the capsule's data pointer is the device pointer, not a host one.
    out = d.__dlpack__()
    assert capsule_data_ptr(out) == d.device_ptr
    assert _CAPI.PyCapsule_GetName(out) == b"dltensor_versioned"
    legacy = d.__dlpack__(max_version=(0, 9))
    assert _CAPI.PyCapsule_GetName(legacy) == b"dltensor"
    assert capsule_data_ptr(legacy) == d.device_ptr
    del out, legacy
    gc.collect()  # unconsumed capsules free their holder, not the device buffer


def test_device_dlpack_capsule_honours_readonly_and_rejects_copy():
    d = telvax.from_dlpack(fake_device_capsule(flags=1))
    assert d.readonly
    out = d.__dlpack__()
    managed = ctypes.cast(
        _CAPI.PyCapsule_GetPointer(out, b"dltensor_versioned"),
        ctypes.POINTER(_DLManagedTensorVersioned),
    ).contents
    assert managed.flags & 1, "the read-only bit survives the round trip"
    with pytest.raises(telvax.TelvaxError, match="device copy"):
        d.__dlpack__(copy=True)
    with pytest.raises(telvax.TelvaxError, match="copy=True"):
        telvax.from_dlpack(fake_device_capsule(), copy=True)
    with pytest.raises(BufferError, match="device tensor is on device"):
        d.__dlpack__(dl_device=(13, 9))


def test_device_dlpack_capsule_rejects_bad_dtype_layout_and_device():
    with pytest.raises(telvax.TelvaxError, match="unsupported DLPack dtype"):
        telvax.from_dlpack(fake_device_capsule(dtype=(5, 64, 1)))  # complex64
    with pytest.raises(telvax.TelvaxError, match="C-contiguous"):
        telvax.from_dlpack(fake_device_capsule(strides=(1, 2)))
    with pytest.raises(telvax.TelvaxError, match="not CPU or CUDA"):
        telvax.from_dlpack(fake_device_capsule(device_type=18))
    with pytest.raises(telvax.TelvaxError, match="null data pointer"):
        telvax.from_dlpack(fake_device_capsule(ptr=0))
    # The modern kDLCUDA (13) is accepted too, and re-exported as kDLGPU (2).
    d = telvax.from_dlpack(fake_device_capsule(device_type=13))
    assert d.__dlpack_device__() == (2, 1)


def cuda_torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    return torch


def test_torch_cuda_dlpack_round_trip_is_pointer_equal():
    torch = cuda_torch()
    x = torch.arange(6, dtype=torch.float32, device="cuda").reshape(2, 3)
    d = telvax.from_dlpack(x)
    assert isinstance(d, telvax.DeviceTensor)
    assert d.device_ptr == x.data_ptr(), "torch -> DeviceTensor, no host copy"
    assert d.shape == (2, 3) and d.dtype == "float32"
    assert d.__dlpack_device__() == (2, x.device.index or 0)
    assert capsule_data_ptr(d.__dlpack__()) == x.data_ptr()

    y = torch.from_dlpack(d)
    assert y.data_ptr() == d.device_ptr == x.data_ptr(), "DeviceTensor -> torch, no copy"
    assert y.shape == (2, 3) and y.dtype == torch.float32
    y[0, 0] = 42.0
    torch.cuda.synchronize()
    assert x[0, 0].item() == 42.0, "one buffer: a write on one side is visible on the other"
    del y
    gc.collect()
    torch.cuda.synchronize()
    assert x[0, 0].item() == 42.0


def test_torch_cuda_device_capsule_outlives_the_producer():
    torch = cuda_torch()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device="cuda")
    src_ptr = x.data_ptr()
    d = telvax.from_dlpack(x.__dlpack__())
    assert isinstance(d, telvax.DeviceTensor) and d.device_ptr == src_ptr
    del x
    gc.collect()
    torch.cuda.synchronize()
    # The producer and its capsule are gone; the owner still keeps the buffer.
    y = torch.from_dlpack(d)
    assert y.data_ptr() == src_ptr
    y[0] = 7.0
    torch.cuda.synchronize()
    assert y[0].item() == 7.0


# ---- Python bridge to the native device kernels (#592) ---------------------------------------


def test_device_tensor_round_trip_keeps_the_device_pointer():
    """A CUDA capsule enters Telvax as a native device value and comes back pointer-equal."""
    prog = telvax.compile("""
fn ident(a: Tensor[f32, 2, 3]) -> Tensor[f32, 2, 3]:
    a
""")
    cap = fake_device_capsule(ptr=0x2000, device_id=1, shape=(2, 3))
    d = telvax.from_dlpack(cap)
    out = prog.call("ident", d)
    assert isinstance(out, telvax.DeviceTensor)
    assert out.device_ptr == d.device_ptr == 0x2000
    assert out.shape == (2, 3) and out.dtype == "float32"
    assert out.device_id == 1, "the device ordinal survives the round trip"
    assert capsule_data_ptr(out.__dlpack__()) == 0x2000
    del out
    gc.collect()

    # A __cuda_array_interface__ buffer takes the same path, keeping its owner.
    src = FakeCudaArray(ptr=0x3000)
    d = telvax.tensor(src)
    out = prog.call("ident", d)
    assert out.device_ptr == 0x3000 and out.owner is src
    del out
    gc.collect()


def test_foreign_pointer_is_not_silently_copied():
    d = telvax.from_dlpack(fake_device_capsule(ptr=0x4000, shape=(2, 3)))
    assert not d.is_compute_ready
    with pytest.raises(telvax.TelvaxError, match="without copy"):
        telvax.to_host(d)


DEVICE_KERNEL_PROGRAM = """
fn dadd(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.add(a, b)

fn dchain(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.matmul(std.tensor.scale(std.tensor.add(a, b), 0.5), b)
"""


def test_native_device_kernels_through_the_python_bridge():
    a = (np.arange(16, dtype=np.float32) % 7) - 3.0
    b = (np.arange(16, dtype=np.float32) % 5) - 2.0
    prog = telvax.compile(DEVICE_KERNEL_PROGRAM)
    try:
        da = telvax.to_device(a.reshape(4, 4))
    except telvax.TelvaxError:
        pytest.skip("no GPU adapter for the native device kernels")
    db = telvax.to_device(b.reshape(4, 4))
    assert da.is_compute_ready and db.is_compute_ready
    # A managed wgpu buffer is not a CUDA pointer: no framework can adopt it directly.
    for capsule in (da.__dlpack__, lambda: da.__cuda_array_interface__):
        with pytest.raises(telvax.TelvaxError, match="no CUDA address"):
            capsule()

    out = prog.call("dadd", da, db)
    assert isinstance(out, telvax.DeviceTensor) and out.is_compute_ready
    got = np.asarray(telvax.to_host(out))
    np.testing.assert_allclose(got, (a + b).reshape(4, 4), rtol=2e-4, atol=2e-4)

    chained = prog.call("dchain", da, db)
    want = (((a + b).reshape(4, 4) * 0.5) @ b.reshape(4, 4)).astype(np.float32)
    np.testing.assert_allclose(
        np.asarray(telvax.to_host(chained)), want, rtol=2e-4, atol=2e-4
    )

    # Inputs were not copied: a second call sees the same device pointers.
    ptr_a, ptr_b = da.device_ptr, db.device_ptr
    prog.call("dadd", da, db)
    assert (da.device_ptr, db.device_ptr) == (ptr_a, ptr_b)


def test_torch_cuda_capsule_round_trip_through_a_program():
    torch = cuda_torch()
    x = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    d = telvax.from_dlpack(x)
    prog = telvax.compile("""
fn ident(a: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    a
""")
    out = prog.call("ident", d)
    assert out.device_ptr == x.data_ptr(), "the CUDA pointer is preserved by the bridge"
    y = torch.from_dlpack(out)
    assert y.data_ptr() == x.data_ptr()
    del y
    gc.collect()


# ---- overhead -------------------------------------------------------------------------------


def test_scalar_calls_cost_microseconds(prog):
    n = 20000
    start = time.perf_counter()
    for i in range(n):
        prog.call("add", i, 1)
    per_call_us = (time.perf_counter() - start) / n * 1e6
    print(f"\nscalar call overhead: {per_call_us:.2f} us/call")
    assert per_call_us < 100, "bridging a scalar call should take microseconds, not milliseconds"


# ---- distributed execution -----------------------------------------------------------------

DIST = """
fn square(x: Int) -> Int:
    x * x

fn collatz(n: Int) -> Int:
    var steps: Int = 0
    var x = n
    while x != 1:
        if x % 2 == 0:
            x = x / 2
        else:
            x = 3 * x + 1
        steps += 1
    steps

fn squares(v: List[Int]) -> List[Int]:
    std.dist.map(v, square)

fn longest(v: List[Int]) -> Int:
    var best: Int = 0
    for steps in std.dist.map(v, collatz):
        if steps > best:
            best = steps
    best
"""


def test_a_python_callable_can_execute_mapped_calls():
    calls = []

    def executor(function, items):
        calls.append((function, len(items)))
        prog = telvax.compile(DIST)
        return [prog.call_json(function, item) for item in items]

    prog = telvax.compile(DIST)
    assert prog.call("squares", [1, 2, 3]) == [1, 4, 9], "without an executor it runs locally"
    prog.set_executor(executor)
    assert prog.call("squares", [4, 5, 6]) == [16, 25, 36]
    assert calls == [("square", 3)]


def test_executor_errors_surface_as_telvax_errors():
    prog = telvax.compile(DIST)

    def broken(function, items):
        raise RuntimeError("cluster is down")

    prog.set_executor(broken)
    with pytest.raises(telvax.TelvaxError, match="cluster is down"):
        prog.call("squares", [1])

    prog.set_executor(lambda f, items: ["not json"])
    with pytest.raises(telvax.TelvaxError, match="invalid JSON"):
        prog.call("squares", [1])


def test_call_json_runs_one_item():
    prog = telvax.compile(DIST)
    assert prog.call_json("square", "12") == "144"
    with pytest.raises(telvax.TelvaxError, match="argument"):
        prog.call_json("square", '"x"')


def test_mapped_calls_run_as_ray_tasks():
    ray = pytest.importorskip("ray")
    import telvax.ray as nray

    ray.init(num_cpus=4, include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)
    try:
        prog = telvax.compile(DIST)
        prog.set_executor(nray.RayExecutor(DIST))
        assert prog.call("squares", list(range(50))) == [x * x for x in range(50)]
        local = telvax.compile(DIST)
        items = list(range(1, 400))
        assert prog.call("longest", items) == local.call("longest", items)
        # Same answers with one task per item.
        prog.set_executor(nray.RayExecutor(DIST, chunk=1))
        assert prog.call("squares", [3, 4]) == [9, 16]
        assert prog.call("squares", []) == []
    finally:
        ray.shutdown()


# ---- enums ---------------------------------------------------------------------------------


ENUMS = """
enum Shape:
    Circle(Float)
    Rect(Float, Float)
    Empty

fn area(s: Shape) -> Float:
    match s:
        case Shape.Circle(r):
            r * r * 3.0
        case Shape.Rect(w, h):
            w * h
        case Shape.Empty:
            0.0

fn make(kind: Int) -> Shape:
    match kind:
        case 0:
            Shape.Circle(1.5)
        case 1:
            Shape.Rect(2.0, 3.0)
        case _:
            Shape.Empty
"""


def test_enums_use_the_json_shape():
    p = telvax.compile(ENUMS)
    assert p.call("area", {"Circle": 2.0}) == 12.0
    assert p.call("area", {"Rect": [2.0, 3.5]}) == 7.0
    assert p.call("area", "Empty") == 0.0
    assert p.call("make", 0) == {"Circle": 1.5}
    assert p.call("make", 1) == {"Rect": [2.0, 3.0]}
    assert p.call("make", 2) == "Empty"
    with pytest.raises(telvax.TelvaxError):
        p.call("area", "Triangle")


# ---- Option, Map and the shorter syntax ----------------------------------------------------


OPT_MAP = """
fn find(words: List[Text], w: Text) -> u64?:
    words.contains(w) and True
    words.first().is_some() and w.len() > 0
    w.find("a")

fn word_counts(text: Text) -> Map[Text, Int]:
    let counts: Map[Text, Int] = std.map.new()
    for w in text.split(" "):
        counts.insert(w, counts.get(w).unwrap_or(0) + 1)
    counts

fn lookup(m: Map[Text, Int], k: Text) -> Int:
    m.get(k).unwrap_or(0 - 1)

fn maybe(flag: Bool) -> Text?:
    if flag:
        Some("yes")
    else:
        None

fn total(x: Tensor[f32, 4]) -> f32:
    (x * 2.0 + x).sum()
"""


def test_option_and_map_cross_the_boundary():
    p = telvax.compile(OPT_MAP)
    assert p.call("maybe", True) == "yes"
    assert p.call("maybe", False) is None
    assert p.call("word_counts", "a b a") == {"a": 2, "b": 1}
    assert p.call("lookup", {"x": 5}, "x") == 5
    assert p.call("lookup", {"x": 5}, "y") == -1
    assert p.call("find", ["a"], "banana") == 1


def test_tensor_operators_run_from_python():
    p = telvax.compile(OPT_MAP)
    assert p.call("total", np.ones(4, np.float32)) == 12.0


def test_set_is_refused_at_the_python_boundary():
    p = telvax.compile("""
fn make_set() -> Set[Int]:
    std.set.from_items([1, 2, 3])
""")
    with pytest.raises(telvax.TelvaxError, match="cannot be converted to Python"):
        p.call("make_set")
