# Status against the engineering specification

What exists for each part of the original specification, how it was checked, and what is still open.
"Tested" means an automated test in this repository; "measured" means a benchmark run on an Apple
M-series laptop. Things that could not be exercised on this hardware are called out.

## 1. Setup and tooling

| Item | State |
|---|---|
| Rust nightly, edition 2024 | done (`rust-toolchain.toml`) |
| `melior` / `inkwell` | done, against LLVM/MLIR **22** (the specification asks for 18+) |
| `arrow` + `datafusion` 52+ | done: Arrow 59, DataFusion 55 |
| `pyo3` 0.21+ | done: PyO3 0.29 |
| Test runner for `.tvx` programs | done and tested: `telvax test` runs `test_*` functions in a file or a directory, with fixtures (`fixture_*`, `teardown_*`), cases (`cases_*`), mocks (`std.test.mock`) and line coverage (`--coverage`, `--fail-under`). Coverage counts lines, not branches; mocks do not reach method calls (`x.len()`); no parallel runs or test timeouts |
| Workspace crates | all present: `telvax_lexer`, `_parser`, `_ast`, `_hir` (`compiler/semantic`), `_mlir` (`compiler/ir`), `_codegen`, `_runtime`, `_server`, `_cli`; plus `_diagnostics`, `_modules`, `_pkg`, `_lsp`, `_cluster`, `_wasm`, `_bench` |

## 2. Frontend

| Item | State |
|---|---|
| `logos` lexer, `chumsky` parser with recovery | done; recovery keeps later items after an error (tested) |
| Pipeline operator | done; desugared to a call in the HIR |
| Tensor types with shape enforcement | done: shapes are static types, `matmul`/`add`/`reshape`/... check dimensions at compile time (tested) |
| Collections: `List`, `Map`, `Set` | done and tested: `List[T]`, `Map[K, V]` and `Set[T]` share their storage; a `Set[T]` has the element types of a Map key and the methods `insert`/`remove`/`contains`/`len`/`is_empty`/`to_list`, `for` iteration and set algebra. Like `Map`, a `Set` is interpreter-only: the native backend diagnoses it instead of miscompiling it |
| Dynamic frame (`Frame`) | added: `describe()` on a table gives a dynamic `Frame` backed by the same Arrow batch. `std.frame.to_json` writes a pandas-equivalent profile (one object per column with `column`, `rows`, `nulls` and the sorted distinct non-null values as text) and `std.frame.columns` lists the column names; tested against pandas on a small CSV with empty cells. Not done: `read_csv` without an annotation still returns an inferred typed `Table` (not a `Frame`), and `df[col]`, `df.column(name)`, `isna`, `nunique`, `head` and `to_csv` on `Frame` are follow-ups. |
| Pretrained models (`std.onnx` / `std.tokenize`) | done in the normal binary as a native capability (RFC 0036): ONNX Runtime is loaded at the first call from `TELVAX_CAP_PATH` or `~/.telvax/caps/<target>/onnx-runtime-<version>/`, installed with `tvpm install onnx-runtime`. A missing or incompatible library is an `Err` naming the install command and listing the paths tried (tested with a real ONNX Runtime 1.31.0 library). The static `onnx` feature still links it for the transitional `telvax-onnx` build. Not done in this change: `tvpm install onnx-runtime` itself, the package manager's checksum/target/version checks, and the Docker/Colab install steps. |
| Relational types | done as `Table[Row]`: the schema is a class, columns are checked, `t.col` is a typed column. Columns are primitives. Methods that keep the schema: `head`, `tail`, `sort_by`, `sort_by_desc`, `filter`, `concat` (tested), `select` and `group_by` (`sum`, `mean`, `min`, `max`, `count`), whose result row types are inferred from the names. `left_join`, `inner_join` and `right_join` infer the result row from both schemas (keys written in place, a suffix for duplicate names, columns of the unmatched side become `T?`); `pivot` and `melt` get their result rows from the categories, value columns and names written in place. All are tested, including against pandas and DuckDB on the same small tables, and compose in the same pipeline.  Time-series methods on tables: `rolling`, `rolling_by`, `resample` (with an optional IANA zone for DST-aware buckets), `shift`, `diff`, `cum_sum` and `rank`, with the result column type inferred from the reducer and null rules written down in the reference; tested against pandas 3.1.2 including a DST change. The rest of the pandas API is not there yet. The schema is never read from a file by the compiler: `telvax schema data.csv` prints the `type` to paste (CSV, Parquet, Arrow) |
| Date, Timestamp and Duration operators | done and tested (RFC 0040, issue #481): `date + n` adds whole days and keeps `Date`, `t + d` / `t - d` keep `Timestamp`, two `Duration`s add, subtract, compare and test equal as values, and dates and timestamps order as their ISO text. The checker lowers the operators to `std.time` calls; `std.time.add` and `std.time.sub` are type-preserving and `std::time::sub`, `duration_add` and `duration_sub` are new std functions. The ISO text of `Table` columns and the JSON form are unchanged, and `value::compare` / `Value::equals` accept `Duration` so generic order and containers agree. The native backend diagnoses the std time calls it cannot lower instead of miscompiling them. Not defined: `Timestamp - Timestamp` (a precision question) and zone-aware operators (`add_days_in_zone` returns a `Result`); use the function forms. |
| Typed vector store (`std.vecstore`) | done in the runtime and the checker: `VecStore[D, Row]` declares an `f32` dimension and a struct of scalar metadata fields, built by `std.vecstore.new(dim, metric)` with no capability for a remote service. `insert` gives an id, `search(query, k[, filter])` gives `(score, Row)` pairs in a deterministic order (ties by insertion id) using cosine, dot or negative L2 distance, and `remove`, `len`, `dim`, `metric` and `save` work locally. To query with a typed dimension, `search(query: Tensor[f32, D], ...)` and `insert(vector: Tensor[f32, D], ...)` check `D` before the program runs. `save`/`load` write a safetensors file with an `F32` tensor `vectors` and the dimension, similarity, row type and metadata rows in `__metadata__`. The stand-in `std.vecstore.embed` is the same hashed bag-of-words embedder the RAG tests use. Tested in `runtime/tests/vecstore.rs` against a brute-force reference on the same vectors, with and without a metadata filter and after a file round trip; the native backend diagnoses it as unsupported. |
| AST for pipelines, tensors, endpoints | done |

## 3. Execution backend and interoperability

| Item | State |
|---|---|
| Call depth | the interpreter stops at 2000 nested calls (`stack overflow: call depth limit reached in f`), measured on the interpreter of 1.0.0: 1000 calls work and 10000 do not. Raise it with `--max-depth N` on `run`, `test`, `profile` and `repl`, or with `TELVAX_MAX_DEPTH=N`; the native stack grows on demand, so raising it is safe. The native backend (`telvax build`) has no language limit of its own: it uses the machine stack and was not measured here. Tail calls are not optimised, so a self-recursive function uses one frame per call |
| Saving models (`std.model`) | done: `save` and `load[T]` of any struct of tensors, `Sparse`, the fitted steps of `std.ml` and plain values, in the safetensors format (read by Python's `safetensors`, tested), with the type checked on load and damaged or newer files refused. Not done: embedding a model in a `--serve` binary (`std.fs.embed` reads text only) and checking a model against an endpoint's type at start beyond `describe` |
| Tabular ML toolkit (`std.ml`) | done in the runtime: splits (shuffled, stratified, by time, `k_fold`), regression and classification metrics with scikit-learn's definitions, `classification_report` with its text, `roc_auc`, and the fitted steps `Scaler`, `LabelEncoder` and `Features` (standard scaling and one-hot learned on the training rows; a target given as a feature is refused when fitting). Tested against scikit-learn 1.5.2 on the same data. Saving the steps is #256; the models are #242. `std.ml.fit_logistic` (RFC 0046, #582) now fits the multinomial logistic head entirely in native code with the same arithmetic as the interpreted L-BFGS path, checked bit for bit in `runtime/tests/fit_logistic.rs`; validated with a head benchmark in `benchmarks/nn/fit_logistic.tvx`. Follow-up: `learn.linear.fit_logistic` in the separate `telvax/learn` package still drives the interpreted loop and has not been switched over to the native kernel; that adoption (and its release dependency) is outstanding |
| Sparse matrices (`std.sparse`) | done in the runtime: `Sparse`, `f32` in CSR form, built from rows of `(column, value)`, triplets or a dense tensor; row and column selection, sums and counts, L2 row normalization, scaling, transpose, and products with dense vectors and matrices in native code (tested against a dense reference). The shape is checked when it runs, not in the type; no Arrow conversion and no GPU or native-backend path yet |
| Tensors and tables backed by Arrow | done in the runtime (`ArrayRef` / `RecordBatch`). Reading a table column as a tensor shares the buffer (tested by pointer equality) |
| Native image kernels | `std.image.resize` and `std.image.normalize` lower to MLIR loops in the native backend when the tensor shape is static; differential JIT tests compare them with the interpreter on real PNG/JPEG pixels within `f32` tolerance. `telvax run` keeps the interpreter path. `load`/`decode` stay interpreter-only (their `Result` and symbolic dimensions are not native types), so capability checks and the 100 MB limit are unchanged; the native path aborts with a named message on a bad dimension or list instead of returning an `Err` |
| Ingestion from CSV, Parquet, memory | done and tested (CSV and Parquet round trips, `from_rows`, JSON). CSV and Parquet files are decoded into Arrow arrays; Arrow IPC (Feather v2) files are memory-mapped (`read_ipc`, `write_ipc`). Arrow Flight (client, `read_flight` / `write_flight`) is an optional build feature, tested against an in-memory server only. Tables can be cut into chunks (`split`, `read_*_batches`), and `std.table.lazy_csv`/`lazy_parquet` now hold a re-openable source with ordered `take`/`filter`/`map` transforms: batches are decoded on demand, `to_rows`/`len`/`collect` force them and other table operations force through the same path, with identical row-type, null, `Date` and `Timestamp` semantics (RFC 0042, tested in `runtime/tests/lazy_tables.rs`). Columns typed `T?` hold nulls; other columns reject them. `Date` and `Timestamp` columns are Arrow temporal types, but their values are ISO-8601 `Text` in the program; `std.time` builds them, reads their parts, adds days and works in IANA zones (DST-aware), consistently with the columns |
| Arrow C Data Interface | done through the Arrow PyCapsule protocol (`__arrow_c_array__`, `__arrow_c_stream__`): PyArrow and Polars in and out without copies (tested) |
| PyO3 bridge, NumPy / PyTorch | done: NumPy `__array_interface__`, PyTorch through NumPy, pointer equality checked (tested with real NumPy, PyTorch, Polars); PyTorch and JAX now also go straight through DLPack (below) |
| DLPack interop (`__dlpack__` / `from_dlpack`) | done (issue #489): zero-copy over Arrow host buffers with NumPy, PyTorch and JAX, and over CUDA device buffers with PyTorch. Pointer equality, shared writes, capsule lifetime and mutability rules are tested; the device tests ran on a physical NVIDIA GPU. CPU imports require `kDLCPU` and C-contiguous data; device imports accept `kDLGPU`/`kDLCUDA` and keep the device pointer, dtype, device id and a strong owner reference with no host copy. Other devices, non-contiguous layouts, unsupported dtypes and `copy=True` on a device are refused with clear errors. The same pointer is adopted as a native device tensor by the Python bridge and comes back pointer-equal; rules documented in `python/README.md` and `docs/guide/tour.md` |
| `cuda_array_interface` | protocol implemented (`DeviceTensor` adopts and re-exports a GPU buffer by pointer), tested with stand-in objects and with a real CUDA PyTorch tensor; device tensors also speak DLPack in both directions. The runtime has a device-resident `Tensor[f32, ..]` value (pointer, device, shape) with its own native kernels; a foreign CUDA pointer is adopted without change rather than silently copied. Device-tensor kernels execute through wgpu (Metal, Vulkan/DX12 on Windows), not through a CUDA driver (#592) |
| Python device bridge (#592) | done: `telvax.to_device`/`to_host` and the PyO3 value conversions pass DLPack/CUDA capsules into the native device tensor without a host copy and back out pointer-equal (device ordinal and shape too). Tests cover NumPy, PyTorch and JAX host capsules, a CUDA PyTorch tensor, and a chained device-kernel program compared with the interpreter. A Telvax-managed wgpu buffer has an opaque handle, so its DLPack/CUDA interface is refused rather than handing a framework an unusable pointer |
| Scalar bridging overhead | measured: 0.3-0.6 microseconds per call |
| GPU execution (Metal / Vulkan / DX12) | done and **run on real hardware** (Apple M4 over Metal): `--device gpu` runs `f32` `add sub mul div scale relu sigmoid softmax matmul sum mean dot` as WGSL kernels through `wgpu` (`runtime` feature `gpu`). Tests compare against the CPU path within `f32` tolerance; other operations, other dtypes and int8 matmul stay on the CPU. Each call copies its inputs to the device and the result back, so it pays off for large matrices, not small ones. Operations nested in one expression (`softmax(matmul(relu(matmul(x, w1)), w2))`) keep their intermediate results on the GPU and copy only the leaves up and the final result down (tested by counting transfers); splitting the same code over `let` statements copies each intermediate through the host. Measured on the M4 for a 3-layer network (512x1024 input): 44 ms chained, 47 ms split, 9.0 s in the interpreter on the CPU. The M4 shares memory with the CPU, so avoiding the copies saves little here. Now also run on Globo (Windows 11, NVIDIA RTX 1000 Ada Generation Laptop GPU, driver 581.60) with wgpu built for `dx12` + `vulkan`: the `device_tensor`, `gpu_chain` and `gpu` tests pass, and a chained-device benchmark was sampled with `nvidia-smi` during execution (the chained device benchmark took 34.63 ms against 182.05 ms for the same 256x256 seeded batch in the interpreter (max absolute difference 0); `nvidia-smi` sampled GPU memory rising to 153 MiB while it ran). On a discrete GPU keeping intermediates on the device avoids real bus copies |
| NVIDIA GPUs (PTX) | Server-compileable acceptance slice (a) of RFC 0049 (#621, #622) is implemented and tested on a GPU-less Linux aarch64 server: `cuda = ["dep:libloading"]` is independent of `ort/cuda`; the exact CUDA Driver API (29 symbols) and cuBLASLt (15 symbols) C-ABI tables load dynamically with `TELVAX_CUDA_PATH`/`TELVAX_CUBLASLT_PATH` lookup and named errors; `cuModuleLoadDataEx` JIT options, module caching, `cuLaunchKernel`, buffer lifetime and explicit transfers are wired. `compiler/accel/src/ptx.rs` emits 32 deterministic kernels (pairwise-128 `partial_sum_f32`, `partial_dot_f32`, `combine_f32`, `matmul`, `f16`/`bf16` elementwise/matmul, `adamw_f32`, `gt_zero_f32`, `broadcast_f32`, `transpose_2d_f32`) with no atomics or FMA contraction; embedded `kernels.sm_80.ptx` is checked against the launch ABI. cuBLASLt maps row-major GEMM onto column-major descriptors, cached heuristic algo, 32 MiB workspace and device bias epilogues. `DeviceTensor` owns a real `CUdeviceptr`, exports pointer-equal `__cuda_array_interface__`/DLPack descriptions, and `std.autograd`/`std.optim` run forward, backward and AdamW on device buffers with zero implicit host copies. Stand-in `libtelvax_fake_cuda.so`/`libtelvax_fake_cublasLt.so` tests pass (ABI, JIT, descriptor mapping, bit-identity to `runtime/src/accum.rs`, autograd/optimizer parity, pointer equality, diagnostics), along with `cargo check --features cuda`, `cargo test -p telvax_accel --features llvm` and `cargo fmt --all --check`. **Real GPU execution on the RTX 5090 host (sm_120, driver >= 570, CUDA 13) is explicitly deferred**: actual PTX launches, cuBLASLt half GEMM parity, PyTorch/JAX DLPack pointer equality, `nvidia-smi` VRAM accounting and CPU/GPU training benchmarks remain to be run there (acceptance slice (b)). No NVIDIA GPU or CUDA driver was present on this server.** |
| TPUs (StableHLO) | `telvax build --emit stablehlo` translates straight-line tensor functions (assignments, `std.tensor` calls, `+ - * /`, calls between such functions) to StableHLO text; functions with loops, branches or other types are reported as skipped. The output is **not run through XLA/PJRT or on a TPU** |

## 4. MLOps and deployment

| Item | State |
|---|---|
| `@endpoint` -> routing table, validation, JSON | done (`telvax_server`); validation derives from the types, including tensor shapes (tested). `{name}` segments of the path are read into parameters (tested); the request (method, path, headers) is read through a `Request` parameter (tested); the status and headers of the answer are set with `Response` (tested) |
| `std.task.spawn` | done: a task outlives the request that started it under `telvax serve` (tested end to end); `on_error` hears of a failure (tested); no handle, no cancellation, no queue |
| `std.task.spawn` | done: a task outlives the request that started it under `telvax serve` (tested end to end); no handle, no cancellation, no queue |
| `std.cache` | done: limit, expiry and least-recently-used per shard (tested); the type of the values is not checked, `Cache[V]` of RFC 0014 is not there yet |
| Speed | measured on a service of two modules: one request of 100 texts takes 3.6 ms (it took 15 ms), 10 clients at once give 1,170 requests per second on 10 cores; the function bodies are compiled to closures the first time they are called (the tree walker still runs under `profile`, `--coverage`, a debugger and a step limit); the interpreter still allocates for every `Text`, `Option` and list it makes; a call keeps its arguments (up to four) and its locals (up to twelve) in place, and on the scorer of that service the allocations went down by 44% and the time of one thread by about 15% (measured, with a `Value` of 24 bytes; the requests per second at 10 clients stayed within the noise of the machine) |
| Counters with labels, gauges | done: `std.metrics.count(name, labels, by)`, `std.metrics.set(name, value, labels)` for a gauge, and `--process-time-header` (tested; no histograms of the program) |
| `serve --watch` | done: watches the entry file, its modules, the files it embeds, `telvax.toml` and `telvax.lock` by polling, checks the program when one changes and restarts the server on the same port; a change with errors keeps the old server (tested end to end on Unix). It restarts the whole process, so memory is lost and `on_start` runs again; not tried on Windows |
| Stopping `serve` | done: `SIGTERM` finishes the requests, waits for the background tasks up to `--shutdown-wait`, `/healthz` says 503 meanwhile (tested with a real signal on Unix; not tried on Windows) |
| `serve:` block | done: the options of `serve` (`metrics`, `log_format`, `log_level`, `cors`, `rate_limit`, `security_headers`, `process_time_header`, `trust_proxy`, `shutdown_wait`, `error_format`, `static`) written in the entry file, and `on_start: [names]`, functions that run before the server listens and stop the start if they fail (tested); `check` reports wrong names, types and values; a variable and a flag win over it; a bundled binary keeps it (tested). Values are literals, or `env("NAME", "default")` for a variable read at start (tested), with the names of `on_start` aside; the text of a variable is not converted (`100` is not `100/min`); the binary keeping `on_start` was tried by hand, not tested |
| Error format | done: `--error-format detail` gives `{"detail": ...}` and `422` for a body that does not fit, and the OpenAPI document follows (tested end to end); the default is unchanged |
| `@middleware` | done: `fn(Request, Next) -> Response` marked `@middleware` and listed in `middleware:` of `serve:`, inside the built-in options, running in the interpreter on every request; `next(req)` gives the `Response` of the rest of the chain, to change the status and headers of (tested end to end); no access to the body, no scope by path |
| `std.log` | done: `debug`, `info`, `warn`, `error` with `Text` fields, in the format and at the level of `serve` (tested); no logger objects, fields are text only, and the request id is not added to the lines of the program |
| `std.random` | done: `uuid` (version 4) and `int(low, high)` from the operating system (tested); `Generator.new(seed)` with `int`, `float`, `choice`, `shuffle` and `sample` (xoshiro256**, the numbers of a seed are fixed and tested against another implementation); no distributions yet (`normal`, `gamma`) |
| `@endpoint` -> routing table, validation, JSON | done (`telvax_server`); validation derives from the types, including tensor shapes (tested). `{name}` segments of the path are read into parameters (tested); the request (method, path, headers) is read through a `Request` parameter (tested); the status and headers of the answer are set with `Response` (tested); `Response.events` streams `text/event-stream` (tested); a field with a literal default or typed `T?` may be left out of the body (tested) |
| `--cors`, `--rate-limit`, `--security-headers` | done (tested). The rate limit is a fixed window per client, in memory, so it is per process; CORS has no credentials |
| `--metrics`, `--log-format` | done: `/metrics` in the Prometheus format, a log line per request with a level that `--log-level` filters, `x-request-id`, and the W3C trace context: a `traceparent` kept from the request or started, its trace id in the request line and in the lines of `std.log`, and sent on by `std.http.client`; spans of the requests and of the calls to services exported over OTLP/HTTP JSON when `OTEL_EXPORTER_OTLP_ENDPOINT` is set, and `on_error` hooks (tested); no spans for work started with `std.task`, and the histogram buckets are fixed |
| OpenAPI | done: `/openapi.json` and `/docs` come from the endpoint types (tested); no named components, no `T?`/enum detail, no `Response` body schema |
| Embedded Axum server | done, but the handlers run in the **interpreter**; native binaries do not serve HTTP |
| `telvax build --serve` | done: one binary containing the program (all modules, no source tree needed at run time) and the files named by `std.fs.embed` (tested) |
| Dockerfile | generated (multi-stage, starts from the published `telvax` image, copies the program's whole directory, distroless runtime) and its content tested. A CI job (`docker`) builds it and calls the container; it passes on `main`. Docker is not available on the development machine |
| Docker image | `Dockerfile` at the root builds `telvax` and `tvpm`; the release workflow pushes it to `ghcr.io/telvax/telvax` (amd64 and arm64, tagged with the version and `latest`). The CI job `docker` builds it and runs `--version`; the publishing jobs only run on a release and have not run yet |
| `std.db.postgres` | done: `execute` and a typed `query` with bound parameters, tested against a real PostgreSQL 17 (`live` feature, `net`); one connection per client, no transactions or pool, and `timestamptz`, `numeric`, `uuid` and arrays must be cast to text |
| Real services | Ollama, OpenAI-compatible chat (`complete`, and `chat` and `stream` with history, a system prompt, options and typed errors), PostgreSQL+pgvector: HTTP clients tested against local stand-in servers; pgvector tested against a real PostgreSQL 17; Ollama exercised against a real local Ollama (`nomic-embed-text`). The OpenAI client was only tested against a stand-in server (no API key) |

## 5. Alpha 0.1.0 targets (`benchmarks/`)

| Target | Measured |
|---|---|
| RAG overhead < 15 ms | with the offline stand-ins: p99 0.88 ms (1 connection), 6.0 ms (8 connections), 2,000 documents. With a real Ollama and a real PostgreSQL+pgvector (500 documents, sequential, LLM stubbed): about 1.9 ms mean overhead, ~6 ms p99, 14 MB RSS (see `benchmarks/README.md`) |
| Base RSS < 30 MB | 17.8 MB idle |
| High-throughput vector ingestion | CSV 19.7 M rows/s, Parquet read 88 M rows/s, 84 K embedded documents/s into the in-memory store |

## 6. Launch

| Item | State |
|---|---|
| VS Code extension with LSP | done: snippets and a language server (diagnostics, hover, completion, definition, references and rename for variables, functions, globals, types, variants, fields and methods, across the files of a project (not into dependencies), formatting, inferred-type hints, module aware; completion is contextual: types, members of built-in and user types, enum variants, closure parameters, table columns in strings, ordered by the expected type) tested over real stdio, and the extension is exercised **inside a real VS Code** (downloaded by `@vscode/test-electron`: language mapping, diagnostics, hover, definition, references, rename, completion, formatting; run locally on macOS and as the `vscode-host` CI job). The TextMate grammar is tested with the real tokenizer. The extension has an icon theme for `.tvx` files. The `.vsix` is attached to each release; it is not yet on the Marketplace or Open VSX (the release publishes there once `VSCE_PAT` and `OVSX_PAT` exist, see `editors/vscode/README.md`) |
| Debugger | done for the interpreter: `telvax dap` is a debug adapter (Debug Adapter Protocol) for the interpreter: breakpoints by line, step over, into and out, pause, the calls in progress, variables that expand (lists, maps, types, variants, tuples), hover/evaluate of a name or a field, and the program's output in the debug console; tested by driving it over stdio like an editor. The VS Code extension uses it (F5, a launch configuration, breakpoints in the gutter), exercised inside a real VS Code that sets a breakpoint and reads the stack and the variables. No conditional breakpoints, no evaluation of other expressions, no stop on a runtime error. The native backend has no debug information |
| Profiler | done for the interpreter: `telvax profile` reports the time and calls of each function (itself and with its calls), the hits and time of each statement, the time, size of inputs and results of each `std` function, and the memory (peak, bytes allocated, allocations; bytes allocated by each function), and writes JSON, flame graph stacks and speedscope files (tested). The time is wall-clock inside the interpreter, so it includes the interpreter's own work; memory counts the whole process, so with several threads a function also counts what other threads allocate. Methods of `Text`, `List` and `Map` are not listed as operations. Programs from `telvax build` (native) are not profiled |
| REPL | done in the terminal and the browser: `telvax repl` keeps definitions (`fn`, `type`, `enum`, `trait`, `extend`, `import`) and variables (`let`, `var`) from one input to the next, shows the value of an expression, checks each input with what came before and leaves the session unchanged on an error, completes with Tab, has history, and loads files (tested as a library and through the binary, and the terminal in a pty by hand), and the same session is a console in the browser playground (tested as the `.wasm` under Node and in a real Chromium). Each input is checked as a function over the variables, so a closure kept in a variable needs the types of its parameters, a number written alone is an `Int`, and `await` is not available |
| Notebooks | done for Jupyter: `pip install "telvax[kernel]"` registers a Telvax kernel over `ipykernel` (cells, shared definitions and variables, the value of the last expression with tables and tensors as HTML, printed output, errors with the line, Tab, Shift+Tab, `:type` and `:vars`), and `%%telvax` runs Telvax cells in a Python notebook; tested against a real kernel over ZeroMQ sockets, in a fresh virtualenv from the built wheel, and in IPython. Not tried in a notebook front end (JupyterLab, VS Code). Output appears when a cell ends, a running cell cannot be interrupted, and cells are highlighted as Python. No `.ipynb` tooling (`telvax fmt` and `check` do not read notebooks) |
| WebAssembly playground | done: the engine is tested as a real `.wasm` under Node (check, run, hover, step limit) and the page itself runs in a **real Chromium** through Playwright (load, run, Ctrl+Enter, type errors, runtime errors, examples, share link; run locally and as the `playground-browser` CI job). Only Chromium has been tried |
| Documentation with runnable examples | partly done: the code blocks of the README, the tour and the use cases, and every file in `examples/`, are checked, formatted and (with `fn main`) run by `cargo test` (`cli/tests/docs.rs`). Blocks that are pieces of a program are marked `ignore`. `telvax doc` writes a Markdown reference from signatures, types and the `#` comments above each item (tested as a library and through the binary). It has no HTML output, does not link between types, and does not run examples found in comments; `docs/reference/` is empty |
| Dual Apache-2.0 / MIT | done |

## 7. Ecosystem

| Item | State |
|---|---|
| `tvpm` package manager | done: manifests, semver resolution with backtracking, lockfile, directory and HTTP registries, checksums, yank, `import` across files and packages (tested end to end) |
| Distributed backends | `std.dist.map` runs on local threads, on `telvax worker` processes (coordinator with retries and token auth; node loss tested with workers on one machine) or on **Ray** (tested against a real local Ray cluster). Multi-machine runs were not tried |
| Quantization passes | `--quantize int8` lowers `f32` `matmul` to a symmetric per-tensor int8 kernel with i32 accumulation, in both the interpreter and the MLIR lowering; the two agree bit for bit (tested). `--quantize int8-channel` and `--quantize int4-channel` (interpreter only; the native backend refuses them) use one scale per row of the activations and per column of the weights, the latter with 4-bit weights. With columns 1000x apart in magnitude the worst relative error is 100% per-tensor, 0.75% per-channel int8 and 18% per-channel int4 (tested). Only `matmul`; scales are computed per call, so there is **no calibration** against sample data |

## 8. Fraud detection benchmark: RFC 0047 columnar pipeline (issues #631-#637)

Measured on `telvax/telvax-benchmarks` small (100k rows, 2 vCPU / 11 GB server, debug build,
`TELVAX_BIN` pointing at the built binary, `scripts/run-one.sh telvax small`). Python's warm
median is **0.171 s / 253 MB**; the pre-#638 Telvax measurement was **24.080 s / 303.6 MB**
(stage breakdown: ingestion 0.40 s, features 0.67 s, split+standardize ~16 s, training 0.85 s,
inference 0.008 s, evaluation+checksums ~1.5 s).

| Stage / metric | Before RFC 0047 §4 slice | After RFC 0047 §4 slice |
|---|---:|---:|
| Ingestion (`std.table.read_parquet`) | 0.40 s | 0.111 s |
| Features (`std.table.sql` + `to_rows`) | 0.67 s | 0.044 s |
| Split + standardize (+ feature SHA) | ~16.0 s | 0.126 s |
| Training (`std.ml.fit_logistic_sgd`) | 0.85 s | 0.076 s |
| Inference (`std.ml.predict_logistic_sgd`) | 0.008 s | 0.00060 s (33.1M rows/s) |
| Evaluation | ~1.5 s | 0.102 s |
| Total | **24.080 s** | **0.583 s** |
| Peak RSS | 303.6 MB | **125.0 MB** (-50.6% vs Python's 253 MB) |
| AUC / F1 / log loss | 0.830499 / 0.008734 / 0.261214 | 0.830499 / 0.008734 / 0.261214 (exact) |
| 9-feature SHA-256 | exact | exact: `6538b82ddfa949a00bd93ecb167841aaf1382be0926e5eadf045b391003239f1` |
| Predictions SHA-256 | exact | exact: `54081006254d793e15ce9adaafc745d43966f3fb93edb87f28450a838724f801` |

What landed (RFC 0047 §4, zero-copy columns and native accumulation codegen):

* Compact `VecVal` storage (RFC 0047 §4): `F64`, `I64`, `F64Rows` (row-major fixed-width `f64`
  matrix), `I64Range` and `RowView` (immutable Arrow-backed `List[Row]` view). Semantics are
  unchanged: any mutating operation materialises boxed storage first. `std.table.to_rows` now
  returns a `RowView` instead of allocating one `Value::Struct` per row, and
  `std.bytes.from_floats` / `std.tensor.from_vec` read compact `f64` buffers directly.
* Compiled vectorized kernels for `std.iter.map`, `flat_map` and `sum` (`runtime/src/vec_kernel.rs`):
  each closure's HIR body is compiled once to native Rust code over the compact buffers or Arrow
  column arrays, with no per-element `Value` boxing or interpreter dispatch. Captured small numeric
  lists become compact environment buffers; trivial pure user functions are inlined.
* Bytecode-compiled `f64` scalar expressions (`runtime/src/f64_expr.rs`): row-wise transforms such
  as `(e.1 - mu[e.0]) / sd[e.0]` and constant-folded `std.math.round_to(x, 9)` run in a single
  native loop with a fixed stack, preserving the deterministic pairwise/bit-level rounding contract.
* Dev-profile optimization of `telvax_runtime`, Arrow, Parquet and Parquet codec crates so the
  debug benchmark binary no longer pays unoptimized decoder and kernel costs.

Earlier RFC 0047/0050 work on develop remains in place: `std.bytes.from_floats`, native sort with
`Float` keys, amortized O(1) list append, Arrow-native feature SQL lowering, deterministic
pairwise-128 accumulation and native streaming logistic SGD.

Remaining gap (honest):

* **Total time target (≤ 0.170 s) is not met**: 0.583 s, about 3.4x Python's 0.171 s,
  a 41x improvement over 24.080 s. The remaining time is spread across ingestion 0.111 s,
  evaluation 0.102 s (interpreted `auc_of`, F1 and log-loss loops), training 0.076 s,
  features 0.044 s, split+standardize 0.126 s, plus ~0.12 s of program setup/JSON formatting.
* **Inference throughput target (≥ 1.5x Python overall) is not met**: 33.1M rows/s vs Python's
  26.7M rows/s (1.24x); the 0.5 ms threshold for 19,827 rows is not reached in a debug build.
* **Peak RAM target (≤ 178 MB, -30% vs Python) is met**: 125.0 MB, a 50.6% reduction vs Python
  and 58.8% below the 303.6 MB pre-#638 measurement.
* Quality and both SHA-256 checksums match Python exactly. Medium-scale (500k rows) trajectory
  and memory scaling were not re-measured for this slice; batch streaming beyond compact
  whole-matrix views and native codegen for general interpreted `while`/`for` loops remain open.

## 9. RFC 0055: native standardization and evaluation metrics (#664, #665)

`std.tensor.standardize` (RFC 0055 §1, #664) computes column means and population standard
deviations over `Tensor[f64, N, D]` with the pairwise-128 contract of RFC 0050, uses `sd = 1.0`
for zero-variance columns, returns `(x', mu, sd)` for reusing the statistics on a test tensor and
reports named errors on shape mismatch or non-finite statistics. The compiled vectorized path
recognises the canonical train/test standardization block and runs it directly over the Arrow
column buffers of `RowView`, with a strict HIR match and an interpreter fallback. Compact
`f64` row kernels and direct Arrow column reads replace per-element `Value` boxing.

Measured on `telvax-benchmarks` small (100k rows, median of 7, 2 vCPU): `split+standardize`
**0.0063 s** vs **0.1177 s** before #664 and Python's **0.0056 s** (18.6x faster, now 1.13x
Python). Exact features SHA-256
`6538b82ddfa949a00bd93ecb167841aaf1382be0926e5eadf045b391003239f1`, predictions SHA-256
`54081006254d793e15ce9adaafc745d43966f3fb93edb87f28450a838724f801`, and exact AUC / F1 /
log loss 0.830499 / 0.008734 / 0.261214.

`std.metrics.auc` / `f1` / `log_loss` / `rank_sum` (RFC 0055 §2, #665) run natively over compact
`f64` score/probability buffers and `i64` labels, with rank-based AUC (average ties, `-0.0 == 0.0`,
NaN last), `[1e-15, 1 - 1e-15]` clipping, pairwise-128 summation and named errors on length,
dtype or out-of-range labels. Compiled block lowering recognises the canonical `pairs`/`auc_of`
idiom and the F1/log-loss accumulation loops, with strict HIR and storage checks and interpreter
fallback; `std.tensor.to_vec` and `std.iter.enumerate`-fed metrics now use compact buffers.

Measured on the same small fixture (median of 7) after both #664 and #665: `evaluation`
**0.0142 s** vs **0.1048 s** before #665 and Python's **0.0164 s** (7.4x faster, 1.15x Python),
`split+standardize` **0.0063 s** (Python 0.0061 s), total **0.3113 s** vs **0.5467 s** before
RFC 0055 and Python **0.1713 s**. Exact quality and both SHA-256 checksums are preserved.
Remaining total-time gap (1.82x Python) is dominated by ingestion (0.087 s vs 0.020 s),
features (0.035 s vs 0.031 s) and program setup/JSON formatting; training is already
competitive (0.069 s vs 0.077 s).

## Known gaps

* `Int` stays 64 bits and an overflow is an error. The decision for #445 was to add `checked_*`, `wrapping_*` and `saturating_*` methods instead of a `BigInt` or an arbitrary precision `Int`, so `Int`'s semantics and the edition do not change: the methods are in `std.math` and work as methods on every integer type. No RFC was needed because the language's `Int` itself is unchanged. Remainder follows the dividend (`-5 % 3` is `-2`), division truncates toward zero, and `//` is floor division.
* The full `telvax` is about 51 MB because of Arrow, DataFusion and Parquet. `telvax-lite` (about 10 MB) leaves out DataFusion and Parquet: `std.table.sql` and `read_parquet` report an error there, while in-memory tables, CSV and everything else work.
* The native backend supports a subset (see the README); SQL, most closures and most of `std` are interpreter-only. `std.image.resize`/`normalize` are native only for statically shaped tensors; `std.image.load`/`decode` (and any `Result`, `?` or symbolically shaped tensor) stay in the interpreter, so a full vision program such as `benchmarks/fruit-classification` still cannot be built with `telvax build`. Phase 1 of RFC 0028 added JIT and AOT lowering for typed tables and `describe()`; phase 2 streams the profile JSON (1M-row `describe()` is now 15% faster than pandas), lowers the `filter` and `with_column` closure grammar with span diagnostics for unsupported bodies, and enforces `fs.read`/`fs.write` capabilities on the native path. Mixed interpreter/native execution inside one AOT binary is not implemented yet: `telvax build` still refuses a function it cannot lower. `benchmarks/tables/README.md` has the release measurements.
* Native strings, vectors and tensors are allocated in per-call frames (`runtime/src/native_alloc.rs`);
  a function's buffers are released when it returns, and a buffer in its result is transferred to the
  caller's frame so it stays alive for the caller. Interned text constants are not owned by a frame
  and are never freed. The loop leak test (`compiler/ir/tests/jit.rs`,
  `native_buffers_are_released_when_a_function_returns`) checks that repeated calls do not grow the
  live count. Still deferred: a buffer that escapes through a closure stored outside the call tree,
  and the 24-byte work buffer of a previous version of integer formatting (now itself tracked).
* RFC 0044 added typed `std.table.sum`/`mean` column reductions: the native C ABI now marshals scalar results with `tv_nt_i64`, `tv_nt_f64` and `tv_nt_is_null` instead of only table handles, and JIT differential tests compare both paths on numeric, `Date` and all-null columns (tested in `compiler/ir/tests/native_tables.rs`). The remaining slice of #486 is documented rather than claimed: a lowered function cannot yet *return* a nullable scalar (`Int?`/`Float?` are rejected with a span diagnostic), so the null flag is exercised by calling the ABI directly; the C-ABI call bridge in the other direction, which would let one AOT binary mix interpreted and native calls, and a pandas comparison for the reductions are still open.
* The interpreter is a tree walker: fine for serving glue, not for heavy numeric loops (use `telvax build`).
* User enums and `match` now lower natively: an enum value is a tag plus enough 64-bit slots for the
  widest variant's scalar payload, and `match` becomes a chain of tag/literal tests with bindings
  passed as block arguments. Payloads must be scalar (`Int`, `Float`, `Bool`); string, struct and
  nested-pattern payloads are diagnosed instead of miscompiled, as are `Result`/`Option` patterns
  (those types are not native values). `Text` ordering (`<`, `<=`, `>`, `>=`) is native and matches
  the interpreter byte for byte; `Text` methods such as `trim` and `to_uppercase` remain
  interpreter-only, as do stored/capturing closures and most of `std`.
* `telvax fmt` takes files and directories (`--check`, `--diff`) and keeps the line breaks you wrote (it fixes indentation, spacing and blank lines); it does not re-wrap long lines and has no settings. `telvax lint` has three rules: unused variables, unused private functions (names that start with `_`) and unreachable `case`s. Each can be set to `allow`, `warn` or `deny` in `telvax.toml` or with flags; there are no comments to silence one line.
* `cargo test --workspace` runs on a Windows runner in CI and passes; it has not been tried on a physical Windows machine, and the native backend is not built there. Each published release is installed and run on Windows, Linux and macOS by the `verify` job of the release workflow.
* PTX and StableHLO output have not been executed on NVIDIA or TPU hardware.

* RFC 0034 (script mode) is implemented: bare assignment declares a binding, `Result` values propagate implicitly inside `Result` functions (explicit `?` still works and is required in non-`Result` code), `std.frame.read_csv`/`rows`/`column` read dynamic CSV, untyped/`Value` endpoint payloads accept JSON, `OnnxModel.save` delegates to `std.model.save`, and `std.json.stringify` accepts `Frame`/`Value`/`Map`. `frame.column` yields `List[Value]` rather than a statically inferred `List[T?]` when the frame's path is a variable. See `benchmarks/fruit-classification/classify_script.tvx`.

## RFC 0048 (half precision and tensor core ops, #619 / #620)

### Dtypes and accumulation (implemented)

* `Prim::F16` and `Prim::BF16` exist as tensor element types only (`Tensor[f16, ...]`,
  `Tensor[bf16, ...]`). The scalar `Float` type remains `f64`: there is no `f16`/`bf16`
  literal or scalar arithmetic. Packed 16-bit buffers are `UInt16Array` tagged with
  `HalfKind` (`f16` = IEEE 754 binary16, `bf16` = bfloat16), with round-to-nearest-even
  conversion via `half` (overflow to infinity, underflow to subnormals or signed zero).
* `std.tensor.to_f16/to_bf16/to_f32/to_f64` are explicit; conversions from half to wider
  formats are exact. `zeros`, `from_vec` and `from_rows` accept half annotations by
  contextual inference.
* Elementwise promotion: `f16 + f16 -> f16`, `bf16 + bf16 -> bf16`, `f16 + bf16 -> f32`,
  half + `f32` -> `f32`, any float with `f64` -> `f64`. Mixing a half tensor with an
  integer tensor is a checker and runtime error naming the dtypes and suggesting `to_f32`.
  (RFC 0048's error example shows `f16` + `bf16` as an error while its promotion table
  and acceptance test 1 require `f16 + bf16 -> f32`; the promotion table is followed.)
* Accumulation for `sum`, `mean`, `dot`, `matmul` and `softmax` uses the RFC 0050
  pairwise-128 order in `f32` when all inputs are `f16`/`bf16`/`f32`, and in `f64` when
  any input is `f64`; the accumulated value is rounded once on storage to the result
  element type. Tested in `runtime/tests/half_dtypes.rs` and `runtime/tests/accum_contract.rs`.
* `std.model.save`/`load` round-trips `F16` and `BF16` safetensors entries. The native
  backend and GPU kernels currently support only `f32`/`f64` tensors; half tensors run
  on the CPU interpreter, and CUDA/cuBLASLt is deferred to RFC 0049 (#621).

### Broadcasting, axis reductions and Transformer ops (implemented in the interpreter)

* NumPy-style right-aligned broadcasting is checked statically in `compiler/semantic/src/stdlib.rs`
  (`Dim::Lit`/`Dim::Named`) and at run time in `runtime/src/tensor.rs`, with
  `std.tensor.<op>: cannot broadcast shapes ... at axis N` diagnostics for both elementwise ops,
  `masked_fill`, `concat` parameters, `rms_norm`/`layer_norm` parameters and `matmul` batch dims.
  (RFC 0048 section 3's `[2,1,4,8] + [3,8]` example is not right-aligned broadcastable: axis 2
  compares 4 and 3; the runtime and checker report that error.)
* `sum`/`mean`/`max`/`argmax` accept optional `axis` and `keepdims` (1-arg forms unchanged);
  `softmax(x, axis, mask)` uses the stable max-subtraction formula with `true`-means-blocked masks;
  `masked_fill`, `causal_mask`, `silu`, `gelu` (approximate and exact), `sin`, `cos`, `rms_norm`,
  `layer_norm`, `concat`, generalized `transpose`, batched `matmul` with broadcast batch dims,
  `top_k` and seeded `sample` (temperature, top_p, top_k over `std.random.Generator`) are implemented.
* Reductions and GEMM use RFC 0050 pairwise-128 accumulation in `f32` (or `f64` for `f64` inputs),
  rounded once on storage. `compiler/ir/src/lower/tensor.rs` now emits the same pairwise-128 order
  for native `sum`/`mean`/`dot`/`matmul`, so interpreter and native JIT agree bit for bit on
  cancellation-heavy `f32` vectors (`compiler/ir/tests/tensor_rfc48.rs`).
* Tested in `runtime/tests/tensor_ops.rs` (parity vs explicit f32 references, shape-error
  diagnostics, broadcasting in `f16`/`bf16`, top_k tie-breaking and sample determinism) and
  `compiler/ir/tests/tensor_rfc48.rs` (native bit identity + unsupported-op diagnostics).
* CPU GEMM microbenchmark on `[4,16,64] x [64,256] -> [4,16,256]` (`f32`, debug build, aarch64
  2 vCPU): ~30 ms mean over 10 interpreter runs (`cargo test -p telvax_runtime --test tensor_ops
  gemm_microbenchmark -- --ignored --nocapture`). No CI latency gate.

### RFC 0048 remaining work (deferred)

* Native MLIR/LLVM lowering for the RFC 0048 ops added in #620 (broadcasting, axis reductions,
  `softmax` with mask, `silu`, `gelu`, `sin`, `cos`, `rms_norm`, `layer_norm`, `concat`,
  generalized `transpose`, batched `matmul`, masked input tensors, `top_k`, `sample`) and for
  `f16`/`bf16` tensors: `telvax build` diagnoses them instead of miscompiling. The native backend
  retains the existing statically shaped `f32`/`f64` rank-2 tensor subset, now with pairwise-128
  accumulation.
* NEON/AVX2 tiled half-precision CPU GEMM kernel (this implementation iterates K in ascending
  128-element blocks pairwise-combined, matching the contract bit for bit, but does not use SIMD
  intrinsics).
* Autodiff adjoints for the new tensor ops (RFC 0051, #623), CUDA/cuBLASLt and PTX execution
  (RFC 0049, #621), device-resident half kernels (#622), NF4 (RFC 0053, #628) and 3B-scale
  weights/sequences (RFC 0052, #630).


## RFC 0051 (autodiff v2, AdamW and training controls, #623 / #624 / #625)

### Implemented and tested on CPU tiny-model fixtures

* `runtime/src/autograd.rs` and `std.autograd` (`#623`, PR #650): dynamic multi-call tapes over
  differentiable `std.tensor` operations. `watch`, `Var.value`/`requires_grad`, `freeze`, `detach`,
  `no_grad`, `retain_graph`, `clear`, `backward(retain_graph, accumulate, scale)`, `grad`,
  `checkpoint`, `mse`, `bce` and `cross_entropy(ignore_index)` are implemented. Every differentiable
  RFC 0048 op has an adjoint with `unbroadcast` for all elementwise ops and broadcast `matmul` batch
  dims; gradients are in `grad_d` (`f32` for `f16`/`bf16`/`f32`, `f64` for `f64`) with RFC 0050
  pairwise-128 reductions. `std.nn` v1 names stay unchanged and all 5 `runtime/tests/nn.rs` tests pass.
* `std.optim` (`#624`, PR #658): `SGD`, `Adam`, `AdamW` with decoupled FP32 weight decay and
  `no_decay`, `LinearWarmup`, `CosineSchedule`, `set_schedule`, `StepReport`, `clip_grad_norm`,
  `clip_grad_value`, `accumulate(microsteps)`, `Optimizer::state`/`load_state`, FP32 master weights
  for `f16`/`bf16` params, static `loss_scale` and named overflow diagnostics. Native helper types
  in `runtime/src/optim.rs` (RFC 0053/0054) remain intact; `runtime/src/optim_v2.rs` adapts its
  handles to `std.lora.Trainer.new` so both roadmaps compose.
* `std.autograd.checkpoint` (`#625`, PR to follow): records only captured inputs and the segment
  closure, recomputing the segment on a local tape during `backward`. Tested for bit-identical
  gradients and reduced retained activation bytes; see `docs/guide/models.md`.

Verification (`CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=1`, 2-vCPU aarch64 Ubuntu, CPU interpreter):

* `runtime/tests/autograd.rs` (7 passed): central finite differences for every differentiable op and
  broadcast case, PyTorch parity for a fixed-seed `[8 -> 12 -> 4]` MLP, multi-call tape and
  `retain_graph`/`accumulate`/`scale`, `no_grad`/`detach`/`freeze`/`clear`, checkpoint bit-parity,
  named diagnostics.
* `runtime/tests/optim.rs` (6 passed): PyTorch AdamW 5-step parity on the same MLP including
  `weight_decay` and `no_decay`, LR sequences, exact clipping factor and clamp, `accumulate(4)`
  equal to one 4x batch, bit-identical `state`/`load_state` resume, `bf16`/`f16` master weights with
  `loss_scale = 256.0` and named overflow error. Reference numbers are in
  `scripts/autograd_reference.py`.
* `autograd::tests::checkpoint_reduces_retained_activations_with_bit_parity` (passed): 4-block MLP,
  bit-identical gradients, retained graph activation bytes `3688 -> 2408` with all 4 blocks
  checkpointed, step time `736 us -> 1056 us`.
* Regression: `runtime/tests/nn.rs` (5 passed), `lora_qlora_sft.rs` (6 passed), `transformer.rs`
  (5 passed), `safetensors_hf.rs` (4 passed), `cargo test -p telvax_hir --test reference` (5 passed,
  `docs/reference/std.md` and `std.segments.json` regenerated). Our changed Rust files are
  `rustfmt`-clean; `cargo fmt --all --check` still reports pre-existing diffs in untouched files
  on `develop`.

### Honestly remaining work

* `Var` is an opaque checker handle: its static shape and dtype are inferred from the annotation at
  `Var.value()` / `std.autograd.grad()` rather than a shape-indexed `Var[d, ...]` type. Gradient
  shape/dtype checks are performed at runtime with the RFC's named diagnostics.
* Native MLIR/LLVM lowering of `std.autograd` and `std.optim` training loops is not implemented:
  `compiler/ir/src/lower.rs` diagnoses unsupported std items instead of miscompiling them. The RFC's
  native CPU training-loop parity test (acceptance 7) is therefore deferred, as is native lowering
  of the RFC 0048 ops added in #620 (broadcasting, axis reductions, masked `softmax`, norms,
  `concat`, batched `matmul`, half tensors).
* Checkpointing reduces CPU interpreter graph activation bytes; peak GPU VRAM reduction on a
  4-block/3B decoder with long sequences and native re-invocable segments are not measured.
* Device-resident tapes and CUDA `backward` over `DeviceTensor` (RFC 0049 / #622) are implemented
  for `add sub mul div scale relu sigmoid matmul sum mean dot` and validated on the stand-in driver;
  real CUDA execution on the RTX 5090 host, cuBLASLt half GEMM parity, dynamic loss scaling, a
  configurable tape node memory budget, and 3B LoRA/SFT end-to-end training on GPU (#630) remain
  out of scope here.

## Decisions on the native backend and the interpreter

### Native subset after issue #455

Freeing buffers, `enum`/`match` and explicit unsupported-construct reporting landed; the bytecode
decision is recorded below. `Text` methods (other than ordering, `len` and `is_empty`) and closures
that are stored in a value or passed to a higher-order function remain interpreter-only: they need a
native representation for function values and a string API with matching Unicode semantics, which
is larger than the slice this change could verify. `telvax build` names the exact construct and
source line when it refuses a function, so the boundary is visible rather than silent.

### Bytecode interpreter (issue #455)

Decision in 1.0: **do not build a bytecode interpreter before growing the native subset.** The
tree walker already compiles a function body to a closure on first use for the serving path (see
section 4, "Speed"), so a second dispatch loop would not remove the cost measured there, which is
`Value` allocation and `std` glue rather than AST traversal. The numeric loops a bytecode VM would
speed up are the ones `telvax build` already lowers through MLIR/LLVM, and growing that subset gives
a larger win than a faster interpreter that cannot change tensor layouts or types. Keeping one
execution model for the debugger, profiler, coverage, step limits and the REPL is worth more than an
unmeasured dispatch optimisation. Revisit with a workload where dispatch dominates *and* the native
backend cannot lower the hot function; that measurement, not a hunch, would justify a second code
path.


## RFC 0052 (Hugging Face loading and native decoder-only Transformer, #626 / #627)

### Implemented and tested on CPU tiny-model fixtures

* `std.model.load_safetensors` / `std.model.load_sharded` (`runtime/src/safetensors_hf.rs`) read
  `F32`, `F16`, `BF16`, `F64`, `I64`, `I32` and `BOOL` from Hugging Face safetensors without
  requiring `__metadata__`. Header length is capped at 104857600 bytes, duplicate JSON keys are
  rejected, offsets are bounds/overlap checked against shape and dtype byte length, and shared
  tensors share one `Arc<TensorVal>` buffer (identical `data_offsets` or `__location__` aliases).
  `load_sharded` resolves `model.safetensors.index.json`, rejects absolute paths and `..`, loads
  each shard once, and verifies `metadata.total_size` by summing all loaded tensor byte sizes
  (including tied alias entries, matching PyTorch's convention). Named errors cover unsupported
  dtype, malformed/truncated header, offsets, shape mismatch, missing shard, path traversal and
  total-size mismatch.
* `std.transformer.Config::from_file` (`runtime/src/transformer.rs`) reads Qwen2/Llama
  `config.json`, validates geometry (`num_key_value_heads` divisibility, `head_dim`,
  `rope_scaling.rope_type` in `default`/`linear`/`llama3`) and exposes accessors as `Config`
  methods. Bare `Tensor` is accepted in type annotations as an opaque tensor type so
  `Result[Map[Text, Tensor], Text]` type-checks.
* `std.transformer.load(dir, strict?)` maps all HF parameter keys onto `CausalLM` (weights stay in
  their file dtype), resolves `tie_word_embeddings` without duplicating bytes, reports missing
  keys and shape mismatches by name, and checks for `tokenizer.json` / `tokenizer.model`.
  `CausalLM.config()` and `CausalLM.params()` expose the config and named parameter tensors.
* `std.transformer.forward`, `std.transformer.KVCache.new` and `std.transformer.generate`
  implement RMSNorm, rotate-half RoPE (`default`, `linear`, `llama3` scaling), grouped-query
  attention with `true`-means-blocked causal mask, SwiGLU FFN, shifted cross-entropy check via
  `std.nn.cross_entropy`, `KVCache` (`append`/`slice`/`len`/`clear`) and greedy default or seeded
  `std.tensor.sample` (`temperature`, `top_p`, `top_k`). Compute is `f32` (or `f64` if any
  operand is `f64`) with RFC 0050 pairwise-128 accumulation at op boundaries.
* `telvax infer` and `telvax chat` run the same `generate` path on CPU; `telvax doctor` reports
  HF loader/tokenizer availability. No Python or PyTorch is used at runtime.
* Verification: `runtime/tests/safetensors_hf.rs` (4 tests: all dtypes, metadata, aliases, named
  errors, sharded indexes, config parsing/validation) and `runtime/tests/transformer.rs`
  (5 tests: forward parity vs an independent NumPy-style reference at `1e-5` F32 and `8e-3`
  BF16 for all three RoPE modes, sharded/tied loading and named errors, KV-cached incremental
  decoding vs full forward, greedy/seeded/EOS generation, shifted cross-entropy). Reference docs
  regenerated with `UPDATE_REFERENCE=1 cargo test -p telvax_hir --test reference`.

### Explicitly deferred

* Real Qwen 2.5 3B / Llama 3.2 3B checkpoints, `wikitext-2` perplexity within 1% of HF, 3B
  layer-by-layer logit parity and 3B `infer`/`chat` latency: require GPU hardware and are tracked
  in RFC 0049 / #621, RFC 0054 and #630. No 3B weights are downloaded or bundled.
* CUDA/cuBLASLt execution (RFC 0049 / #621), native MLIR/LLVM lowering for these `std.transformer`
  entry points (currently interpreter only), and NEON/AVX2 tiled half GEMM.
* Autodiff adjoints / `std.autograd.watch` and LoRA wrapping of `CausalLM.params()` (RFC 0051
  #623, RFC 0053 #628): the differentiability smoke test in RFC 0052 acceptance test 8 cannot run
  until `std.transformer.forward` records `std.nn.Tape` nodes. `std.autograd.cross_entropy`
  implements `ignore_index = -100`, while `std.nn.cross_entropy` does not yet (RFC 0051).
* RoPE `yarn`, `dynamic` and `longrope` scaling, sliding-window attention, chat template (Jinja
  subset) and `tokenizer.model` SentencePiece loading inside `std.transformer.generate` (the
  runtime checks for the file, and `std.tokenize.sentencepiece` constructs such a tokenizer).

## RFC 0053 (LoRA, QLoRA, NF4 and SFT data, #628)

### Implemented and tested on CPU tiny-model fixtures

* `std.lora` (`runtime/src/lora.rs`): `Options::new`, `wrap`, `params`, `set_eval`, `merge`,
  `unmerge`, `merged_model`, `save_adapter`, `load_adapter`, `save_merged`, `sft_loss` plus a
  native `LoraTrainer` (`AdamW`, `CosineSchedule`, gradient accumulation, clipping, seeded RNG).
  `A` is seeded deterministically from `GeneratorVal`, `B` starts at zero, base weights stay
  frozen, and the analytic backward produces gradients only for `A`/`B`. `merge`/`unmerge` track
  the folded FP32 delta, and NF4 bases or double merges raise the RFC-named errors.
* `std.quantization` (`runtime/src/quantization.rs`): canonical 16-entry NF4 codebook, block-64
  absmax, affine uint8 double quantization, low-nibble-first packed codes,
  `quantize_nf4` / `dequantize_nf4` / `quantized_matmul` (pairwise-128 `f32` accumulation), and
  `quantize_model_nf4` on `CausalLM` (frozen linear projections only).
* `std.data` (`runtime/src/data.rs`): JSONL and Parquet SFT readers, `encode_sft` with `-100`
  prompt masking, deterministic seeded `batches` with right padding, and shifted CE with
  `ignore_index = -100`.
* PEFT-compatible `adapter_model.safetensors` / `adapter_config.json` export and HF-layout
  `save_merged` (readable by `std.transformer.load` with zero missing keys).
* Verification (`runtime/tests/lora_qlora_sft.rs`, 6 tests): explicit `W + (alpha/r) B A`
  forward parity within `1e-5` and step-0 base-logit identity; merge/unmerge round trip on F32
  and BF16 and named errors; PEFT keys/config and bit-identical adapter reload; NF4 codebook,
  packing, double quantization, MAE/max-error bounds and `quantized_matmul` parity; JSONL vs
  Parquet token ids, `-100` masking and manual masked-CE loss; end-to-end 20-step LoRA and
  QLoRA tiny-model SFT (held-out loss `4.2002 -> 4.0164` LoRA, `4.2081 -> 4.0004` QLoRA;
  ~0.15 s/step, ~49 MiB peak RSS on the 2-vCPU aarch64 CI host). `cargo test -p telvax_hir`
  (178 check + reference tests) and `cargo fmt --all --check` on changed files passed.

### Explicitly deferred

* `telvax finetune` CLI, `std.checkpoint`/`std.eval` and `benchmarks/llm-3b/` are tracked in
  RFC 0054 / #629.
* Real 3B LoRA/QLoRA SFT, peak VRAM accounting, Python `peft` load check on a real HF checkpoint,
  BF16-semantics comparison against PyTorch PEFT on the same seed, and device-resident NF4
  dequantization kernels require CUDA hardware (RFC 0049 / #621, #622, #630). The CPU NF4
  codebook is bitsandbytes-compatible by contract, but bit-parity with bnb `quant_state` on a
  real QLoRA checkpoint remains to be checked on the GPU validation host.
* The RFC's `0.08 * mean(|W|)` NF4 MAE bound holds on tiny-fixture weights (uniform ~0.2);
  canonical NF4 on standard normal `N(0,1)` block-64 has an intrinsic MAE/mean(|W|) ratio of
  ~0.091, so the test asserts `<= 0.10` there while keeping the exact canonical codebook.

## RFC 0054 (resumable checkpoints, evaluation and 3B benchmark spec, #629)

### Implemented and tested on CPU tiny-model fixtures

* `std.checkpoint` (`runtime/src/checkpoint.rs`): `State::new`, `save`, `load` and `step`/`epoch`/
  `seed`/`params`/`meta`/`optimizer`/`schedule`/`rng` accessors. Snapshots include parameters in
  their exact dtype/shape, FP32 AdamW slots (`m`, `v`, `master`, `step`), cosine schedule state
  and the 4×`u64` xoshiro256** RNG state. Writes `checkpoint.json` (version 1, 2-space indent,
  sorted keys) with per-shard byte sizes and SHA-256, 2 GiB safetensors shards in sorted key
  order, optional PEFT `adapter_model.safetensors` / `adapter_config.json`, and atomic
  `<dir>.tmp-<pid>` + fsync + rename. Load verifies format, version, checksums, duplicate/missing
  keys, optimizer slots against parameter names, RNG algorithm and scheduler/optimizer `base_lr`.
* `std.eval` (`runtime/src/eval.rs`): `perplexity` (and `perplexity_lora`), `exact_match`
  (whitespace-collapse + lowercase normalization) and `latency` (`p50_ms`, `p95_ms`, `ttft_ms`,
  `tokens_per_s`, `warmup`, `runs`), with named errors for non-finite logits or no supervised tokens.
* CLI `telvax finetune` (`cli/src/finetune.rs`) and `telvax eval` (`cli/src/eval.rs`): native
  LoRA/QLoRA SFT (adapter + checkpoint + `train_report.json`) and deterministic eval JSON reports
  with command, `model_sha256` and `data_sha256`. No Python/PyTorch at runtime.
* `benchmarks/llm-3b/`: four-arm specification (`manifest.json`), manual GPU runner (`run.sh`,
  refuses < 24 GiB VRAM and samples `nvidia-smi` every 100 ms), `py_peft_reference.py`,
  `validate_results.py`, `README.md` and `results/.gitkeep`.
* Verification (`CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=1`):
  - `cargo test -p telvax_runtime --test checkpoint_eval`: **4 passed** — `State` save/load manifest
    and SHA-256 verification, modal accessors; bit-identical resume parity after 6 AdamW steps vs
    save at step 2 + load + 2 steps on both F32 and BF16 bases (FP32 master weights, seeded
    dropout/shuffle); integrity/error tests for version 2, corrupt shard checksum, missing `m:<p>`
    slot, `pcg64` RNG, `base_lr` mismatch, older-step overwrite without `force`, missing
    `checkpoint.json` and clean atomic failure; perplexity vs explicit NLL, deterministic greedy
    and seeded `exact_match`, `LatencyReport` math on canned timings and `.tvx` library/CLI parity.
  - `cargo test -p telvax_cli --test llm_cpu`: **1 passed** — CLI `finetune`/`eval` plus four-arm
    CPU benchmark dry run on the tiny fixture; `manifest.json` with SHA-256 and results JSON pass
    `benchmarks/llm-3b/validate_results.py`.
  - `cargo test -p telvax_cli --test tools`: **33 passed** (no CLI regressions).
  - `cargo test -p telvax_hir --test reference`: **5 passed**; `cargo fmt --all --check` clean on
    changed files (4 pre-existing nightly rustfmt diffs in untouched files).

### Explicitly deferred to the GPU validation host

Real 3B four-arm training/evaluation, separated public dataset checksums, held-out perplexity and
quality improvement vs base, PyTorch+PEFT quality parity, peak VRAM, GPU latency/tokens/s, FLOPs
measurements and CUDA checkpoint resume (RFC 0049 / #621, #622, #630). `benchmarks/llm-3b/results/`
contains no 3B results.
