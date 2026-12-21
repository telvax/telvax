# telvax (Python)

Call Telvax from Python and exchange tensors and tables without copying.

## Install

For users, install the published wheel. The `kernel` extra adds the Jupyter kernel and the `%%telvax`
cell magic:

```sh
pip install "telvax[kernel]"
python -m telvax.kernel install     # only if the kernelspec was not registered by pip
```

To work on the bindings from this repository, build the extension with maturin instead:

```sh
pip install maturin
cd python && maturin develop --release     # builds and installs the `telvax` module
python -m pytest tests                     # needs numpy, pyarrow (polars / torch are optional)
```

```python
import telvax, numpy as np, pyarrow as pa

prog = telvax.compile("""
type Row:
    id: Int
    score: f32

fn add(a: Int, b: Int) -> Int:
    a + b

fn double(t: Tensor[f32, 4]) -> Tensor[f32, 4]:
    std.tensor.scale(t, 2.0)

fn best(t: Table[Row]) -> Table[Row]:
    t |> std.table.sql("SELECT * FROM t WHERE score > 1.5")
""")

prog.call("add", 1, 2)                                   # 3   (~0.3 us per call)
out = prog.call("double", np.ones(4, np.float32))        # telvax.Tensor, input buffer is shared
np.asarray(out)                                          # NumPy view of Telvax's memory
prog.call("best", pa.table({"id": [1, 2], "score": pa.array([1.0, 2.0], pa.float32())}))
```

| Interface | Telvax type | Python side | Cost |
|---|---|---|---|
| Arrow PyCapsule (`__arrow_c_array__`, `__arrow_c_stream__`) | `Tensor`, `Table` | PyArrow, Polars, pandas (via Arrow) | zero-copy |
| DLPack (`__dlpack__`, `telvax.from_dlpack`) | `Tensor`, `DeviceTensor` | NumPy, PyTorch, JAX (no NumPy detour); PyTorch on CUDA | zero-copy (CPU or CUDA, C-contiguous) |
| NumPy array interface (`__array_interface__`) | `Tensor` | NumPy, PyTorch (`torch.from_numpy`) | zero-copy (C-contiguous) |
| CUDA array interface (`__cuda_array_interface__`) | `DeviceTensor` | PyTorch, CuPy, Numba | GPU pointer passing |
| PyO3 value conversion | scalars, strings, types you define, `List` | `int`, `float`, `str`, `dict`, `list` | sub-microsecond |

* Functions check argument types and tensor shapes at the boundary: a `Tensor[f32, 2, 3]`
  parameter rejects any other shape, and converts the element type (one copy) when it differs.
* `Program.endpoint(name, payload)` runs an `@endpoint` on a dict; error statuses raise
  `telvax.StatusError` with `.status`.
* `Program.set_executor(callable)` sends `std.dist.map` calls to any scheduler.
  `telvax.ray.RayExecutor(source)` runs them as Ray tasks (tested against a local Ray cluster):

  ```python
  ray.init(); program.set_executor(telvax.ray.RayExecutor(SOURCE)); program.call("process_all", items)
  ```
* `DeviceTensor` carries a GPU buffer through Telvax by pointer and exposes
  `__cuda_array_interface__` again so the next framework adopts it as is. It also speaks DLPack:
  a CUDA capsule becomes a `DeviceTensor` through `telvax.from_dlpack`, and
  `DeviceTensor.__dlpack__` hands one back for `torch.from_dlpack`.
  The pointer is adopted as a native device tensor, so passing a `DeviceTensor` to a program that
  uses `std.tensor` kernels does not copy it through the host. `telvax.to_host` is the one explicit
  device-to-host copy. The CUDA protocols are tested with stand-in objects and with a real
  CUDA PyTorch tensor (and on Windows with an NVIDIA RTX 1000 Ada, see `docs/design/status.md`).

### DLPack: one buffer, no detour through NumPy

`Tensor.__dlpack__` hands out a capsule over the tensor's own Arrow buffer, and
`telvax.from_dlpack` adopts a capsule from NumPy, PyTorch or JAX the same way.
`telvax.tensor` also recognises `__dlpack__` directly, so a PyTorch or JAX array
can be passed to a function without calling `.numpy()` first.

```python
import numpy as np, torch, jax.numpy as jnp, telvax

t = telvax.tensor(jnp.array([1, 2, 3, 4], dtype=jnp.float32))
x = torch.from_dlpack(t)                         # shares t's memory
y = np.from_dlpack(t)                            # shares the same buffer
src = torch.ones(4)
z = telvax.from_dlpack(src)                      # shares src's buffer

assert x.data_ptr() == t.data_ptr == y.__array_interface__["data"][0]
assert z.data_ptr == src.data_ptr()
```

**Lifetime and mutability.** Both directions are zero-copy: there is one buffer,
so a write from either side is immediately visible on the other (a Telvax tensor
has no read-only flag; do not write into an imported capsule that the producer
marks read-only). By default `__dlpack__` exports a versioned
`dltensor_versioned` capsule (DLPack 1.0, flags 0 = writable); a consumer asking
for `max_version=(0, x)` gets a legacy `dltensor` capsule, which NumPy imports
as read-only because the old struct has no writability flag. An exported
capsule owns the buffer: if nobody adopts it, the capsule's destructor frees
it; when a consumer adopts it, the consumer renames it to
`used_dltensor_versioned` / `used_dltensor` and calls our deleter instead —
exactly one free. On import we rename the producer's capsule and keep a
reference to it, then call the producer's deleter when the last Telvax
reference to the buffer goes away. If the producer throws away its capsule or
its array right after the import, the data is still valid until the Telvax
tensor is done with it.

Only CPU (`kDLCPU`) capsules become `Tensor`s and C-contiguous data is required;
other device types raise a clear error rather than being copied to the host.
`__dlpack__(stream=...)` is refused on CPU tensors (`BufferError`).

**Device capsules.** `telvax.from_dlpack` also accepts a CUDA DLPack capsule
(`kDLGPU` or `kDLCUDA`, from a `torch.cuda` tensor or a raw capsule) and returns
a `DeviceTensor`, not a `Tensor`:

```python
x = torch.arange(4, dtype=torch.float32, device="cuda")
d = telvax.from_dlpack(x.__dlpack__())   # or telvax.from_dlpack(x)
y = torch.from_dlpack(d)                 # same device pointer, no host copy
assert y.data_ptr() == d.device_ptr == x.data_ptr()
```

The device pointer, shape, element type and device id are kept as-is, and a
strong reference to the producer's managed tensor becomes the owner: no host
buffer is allocated, and the producer's memory stays alive while the
`DeviceTensor` (or a consumer that adopted its own capsule) needs it. Writes
through either side are visible on the other. `DeviceTensor.__dlpack__` exports
a writable `dltensor_versioned` capsule over the same device pointer (legacy
`dltensor` on request), with a device id matching `__dlpack_device__`. Producers
using either `kDLGPU` or `kDLCUDA` are re-exported as `kDLGPU` (2), the device
value CUDA consumers accept on both the legacy and the versioned path.

A `DeviceTensor` does not synchronise streams: a `stream` passed to
`__dlpack__` is accepted for protocol compatibility and ignored, and the
producer remains responsible for stream ordering. NumPy and JAX cannot hold a
CUDA pointer, so the device path is for PyTorch and other CUDA DLPack
consumers; host tensors keep using the CPU path above. Requests for
`copy=True`, complex or otherwise unsupported dtypes, non-C-contiguous
layouts, other device types and a mismatched `dl_device` are refused with clear
errors instead of silently copying through the host.

### Device kernels from Python

The Python bridge passes the adopted pointer straight into Telvax's native device value, so a
program using `std.tensor` kernels sees the same buffer. `telvax.to_device` uploads a host tensor
once (wgpu Vulkan on Windows/Linux, Metal on macOS, DirectX where available) and returns a
compute-ready `DeviceTensor`; `telvax.to_host` makes the one explicit device-to-host copy:

```python
import telvax, numpy as np

prog = telvax.compile("""
fn dchain(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.matmul(std.tensor.scale(std.tensor.add(a, b), 0.5), b)
""")
da = telvax.to_device(np.ones((4, 4), np.float32))
db = telvax.to_device(np.eye(4, dtype=np.float32))
out = prog.call("dchain", da, db)          # a device tensor; intermediates never cross the bus
host = np.asarray(telvax.to_host(out))     # the one download

# A CUDA capsule goes through the same value unchanged: pointer equality holds.
d = telvax.from_dlpack(torch.arange(6, dtype=torch.float32, device="cuda").reshape(2, 3))
back = prog.call("ident", d)               # fn ident(a: Tensor[f32, 2, 3]) -> Tensor[f32, 2, 3]: a
assert back.device_ptr == d.device_ptr     # no host copy on either side
```

A foreign CUDA pointer (`__cuda_array_interface__` or a DLPack capsule) is carried but is not a
buffer Telvax allocated: kernels refuse to run on it and `to_host` refuses to copy it silently.
Upload the data explicitly with `telvax.to_device` to compute on it; a managed wgpu buffer is not a
CUDA address, so its `__cuda_array_interface__` and `__dlpack__` are refused rather than handing a
framework an opaque handle. Running kernels directly on a CUDA driver buffer needs a CUDA host
launcher (see `docs/design/status.md`).

## Notebooks

```sh
pip install "telvax[kernel]"       # the Telvax kernel (ipykernel) and the %%telvax magic
jupyter lab                        # pick "Telvax" in the launcher or in Kernel > Change Kernel
```

Installing the package registers the kernel (`jupyter kernelspec list` shows `telvax`); if you installed
without pip's data files, `python -m telvax.kernel install [--user | --sys-prefix | --prefix DIR]` does it.

**A Telvax notebook.** Each cell is Telvax: a definition (`fn`, `type`, `enum`, `trait`, `extend`, `import`),
a variable (`let`, `var`), a statement or an expression. Definitions and variables last from one cell to the
next, the value of the last expression is shown, a table or a tensor as HTML, and what the program prints
appears as the cell's output. An error shows the line and defines nothing. Tab completes names, fields and
methods; Shift+Tab shows the type of the name at the cursor. Cells starting with `:` are commands: `:type
<expression>`, `:vars`, `:defs`, `:reset`, `:help`.

**Telvax in a Python notebook.**

```python
%load_ext telvax
```

```
%%telvax
fn double(n: Int) -> Int:
    n * 2
```

```
%%telvax
double(21)
```

The session belongs to the notebook; `%telvax_reset` forgets it and `%telvax_vars` lists the variables.

**From Python code.** `telvax.Session` is the engine of both, and of `telvax repl`:

```python
s = telvax.Session(allow="none", step_limit=1_000_000)   # what it may do, and when to stop an input
s.eval("let x = 5")                                      # {'output': '', 'value': None, 'defined': ['x'], ...}
s.eval("x * 2")["value"]                                 # {'text': '10', 'type': 'Int', 'html': None}
s.type_of("x")  # 'Int'   s.variables()   s.complete("x.", 2)   s.hover("x", 0)   s.reset()
```

Limits: a cell's output appears when it ends, not as it is printed; interrupting the kernel does not stop a
cell that is already running (restart it, or set `step_limit` in the session); a closure kept in a variable
needs the types of its parameters (`let inc = (n: Int) => n + 1`); `await` is not available.
