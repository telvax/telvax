# Open issues: why they are still open and how to close them

This page is the handover for the work on the `develop` branch. Each entry says what is missing,
what was already tried, and the command that proves the issue can be closed. A pull request that
closes one of these should include the output of that command in its description.

Everything below was checked with `cargo test --workspace`; that command passes. `UPDATE_REFERENCE=1
cargo test -p telvax_hir --test reference` regenerates `docs/reference/std.md` and
`docs/reference/std.segments.json` after a std change.

| Issue | Why it is open | How to verify it is done |
|---|---|---|
| #455 | Tracking issue for the native backend: freeing memory, native `enum`/`match`/closures/`Text`, and a report of the construct that made a function unsupported. Interpreter paths work; the native backend diagnoses these constructs instead of miscompiling them. | Implement one subset, add a JIT test in `compiler/ir/tests/jit.rs`, and run `cargo test -p telvax_mlir --features llvm`. Split the issue as work starts. |
| #456 | `telvax fmt` keeps the author's line breaks and has no settings; `telvax lint` has three rules. Changing the formatter touches the edition promise, so it needs a careful idempotence test. | Add wrapping and `telvax.toml` `[fmt]` settings plus the five lint rules; run `cargo test -p telvax_fmt -p telvax_lint` and `cargo run -p telvax_cli -- fmt --check examples/` twice (second run must change nothing). |
| #457 | Needs a physical Windows 11 machine. CI runs on a Windows runner, but the native backend, path/line-ending behaviour and VS Code language server were never tried on real hardware. | Follow the checklist in the issue on a clean machine (`install.ps1`, tour, `tvpm`, `telvax serve`, LSP), write `docs/guide/compatibility.md`, then drop "experimental" from `release.yml`. |
| #459 | `docs/guide/models.md` and the new `std` segments are still English in `docs-pt-br`, `docs-es` and `docs-zh-cn`; there is no banner for a page showing English. The three translation repositories are separate. | Translate the page and the segments in those three repositories, add the banner in `site/scripts/convert.mjs`, and run `cd site && npm test` plus `node scripts/check-links.mjs` after `npm run build`. |
| #460, #465 | The installers and wheels exist (`scripts/build-wheels.py`, `scripts/package-manifests.py`, PR #469) but publishing is opt-in: the release jobs need `PYPI_PUBLISH` and `PACKAGES_TOKEN`. Nothing is published by merging. | Enable those secrets in a release, confirm the wheel installs with `uv tool` and the Homebrew/Scoop/winget manifests validate, then close with the release URL. Run `python3 scripts/test-packaging.py`. |
| #461 | The stale-reference CI check and the new page-registration test (`site/scripts/registration.test.mjs`) already exist. Missing: a changelog draft opened as a PR from merged PR titles since the last tag, and the "Last updated"/translation status. | Run the release workflow with a new tag, confirm it opens a changelog draft PR, and check the status on a translated page. `cd site && npm test` covers the registration part. |
| #477 | Removing `let` changes the grammar and the meaning of a bare assignment; it needs an RFC decision about editions and shadowing. | Add the syntax, keep `var` for reassignment, add parser/checker tests and `cargo test -p telvax_parser -p telvax_hir`; check the frozen programs with `cargo test -p telvax_cli --test editions`. |
| #479 | `from std.text import trim` works for user functions, but std modules have no general import mechanism and no rule for duplicate/conflicting names. | Implement module imports with conflict diagnostics; run `cargo test -p telvax_hir` and add a program that uses `now()` without `std.time.`. |
| #481 | `Date`, `Timestamp` and `Duration` are values; operators need a new primitive or overloads in `check.rs::binary`, `value.rs::compare` and the native lowering. | `t + duration(5)`, `d1 < d2` and `date + days` typecheck and run; `cargo test --workspace` and `cargo test -p telvax_mlir --features llvm`. |
| #483 | A table is still one in-memory Arrow batch; `read_*_batches` exists but there is no lazy table that reads on demand. | Add a lazy reader with a declared row type and a `collect` forcing point; benchmark against the eager path with `cargo run --release -p telvax_bench --bin ingest`. |
| #484 | Joins exist in `t.sql(...)`; typed `join`/`pivot`/`melt` methods with inferred result schemas do not. | Add the methods, infer schemas from both sides, test against pandas/DuckDB on the same small tables with `cargo test --workspace`. |
| #485 | No `rolling`, `resample`, `shift` or `diff` on tables; time-series work goes through SQL strings. | Add the methods aligned with `std.time`, test a DST change against pandas, run `cargo test --workspace`. |
| #486 | Tables, SQL and most of `std` are interpreter-only; `compiler/ir` rejects them with a diagnostic. | Lower the first operations (filter/select/group_by) to Arrow-backed native values; compare both paths on the same file with `cargo test -p telvax_mlir --features llvm` and benchmark with `ingest`. |
| #487 | The `telvax-onnx` build is CPU-only. `ort` has prebuilt CUDA/TensorRT/DirectML artifacts, but no prebuilt ROCm/MIGraphX artifact (AMD needs a local ORT build or `load-dynamic` with a ROCm `libonnxruntime.so`). There is also no GPU here and no native GPU kernel. `cuda_array_interface` is NVIDIA-only; AMD interop goes through DLPack (#489) or Vulkan/wgpu. | Add a provider-selecting build; on AMD, confirm `ROCmExecutionProvider`/`MIGraphXExecutionProvider` is compiled in with `ort::info()` and used; verify a ROCm DLPack round trip with PyTorch; run the stand-in GPU tests with `--features gpu`. |
| #488 | RAG stores embeddings in plain tensors; there is no typed vector store with persistence and metadata filters. | Add `VecStore[D]`, search/top-k and persistence; the end-to-end test must match a brute-force reference. Run `cargo test --workspace`. |
| #489 | PyO3 goes through NumPy's `__array_interface__`; DLPack is the zero-copy protocol PyTorch and JAX also speak. | Add `__dlpack__`/`from_dlpack` with pointer-equality tests from NumPy, PyTorch and JAX (already installed in the bridge tests). |
| #490 | Tracking issue for `std.nn`: autodiff, layers, optimizers and saving a trained model. Needs an RFC for the tensor/autodiff design. | Write the RFC, then layers/loss/optimizer with correctness tests against PyTorch on the same seed; run `cargo test --workspace` and the native benchmark. |
| #491 | Performance: `Set` is faster than CPython up to 20,000 items but 0.69x at 100,000, and the scalar loop 0.34x. Membership is O(1) on both sides; the remaining gap is the interpreter/value layer. The native backend does not lower `Set`. | `python3 benchmarks/features/compare.py --check --n 100000` must pass for both `set` and `set-bulk` (at least 5% faster). A dense-integer bitmap or a native `Set` path is the work; update `benchmarks/features/README.md` with new numbers. |

Commands used by the benchmark and the site:

```sh
cargo build --release -p telvax_cli
python3 benchmarks/features/compare.py --n 20000 --n 100000   # see the script for --check
cd site && npm test
```
