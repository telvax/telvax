//! `std.onnx` and `std.tokenize` (#398): pretrained neural models run by ONNX Runtime, and the tokenizers they need.
//!
//! The normal build loads ONNX Runtime from a shared library the first time a model is used (the `onnx-dynamic`
//! feature, on by default): `tvpm install onnx-runtime` provides it, and without it the call is an error that names
//! the install command. The `onnx` feature still links it statically for the transitional `telvax-onnx` build; the
//! lite build has neither and every function is an error that says so, as `std.table.read_flight` does for `flight`.
//!
//! A model's inputs and outputs are `OnnxValue`s: tensors kept as ONNX Runtime has them, so an output goes back in as
//! an input (the key-value cache of a decoder) without passing through Telvax lists. The operations a generation or a
//! tagger needs on every step are native: `top_k` over the last dimension (a vocabulary of 60,000 at each step of a
//! beam search) and `take_rows` (the reordering of the beams). `rows` splits a `run_batch` output into feature rows
//! straight from the contiguous f32 buffer, without a `floats` + `slice` loop in the interpreter (#580).

use std::sync::Arc;

use crate::RuntimeError;
use crate::value::{Native, TensorVal, Value};

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

/// The data of a tensor: the element types the models of the ports use.
#[derive(Debug, Clone)]
pub enum Data {
    F32(Arc<Vec<f32>>),
    /// A `float32` tensor that shares its Arrow buffer with a `Tensor` (`std.onnx.from_tensor`).
    /// Nothing is copied when a Telvax tensor is handed to a model: the buffer is borrowed as an
    /// ONNX Runtime tensor view for the duration of the run.
    F32Shared(Arc<TensorVal>),
    I64(Arc<Vec<i64>>),
    Bool(Arc<Vec<bool>>),
}

/// A tensor for or from a model.
#[derive(Debug, Clone)]
pub struct OnnxValue {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl OnnxValue {
    fn len(&self) -> usize {
        match &self.data {
            Data::F32(v) => v.len(),
            Data::F32Shared(t) => t.len(),
            Data::I64(v) => v.len(),
            Data::Bool(v) => v.len(),
        }
    }

    fn kind(&self) -> &'static str {
        match &self.data {
            Data::F32(_) | Data::F32Shared(_) => "float32",
            Data::I64(_) => "int64",
            Data::Bool(_) => "bool",
        }
    }

    /// The `float32` elements, without copying, when this is a float32 tensor. Shared tensors
    /// return the very slice of the Arrow buffer that the source `Tensor` holds.
    pub fn f32_slice(&self) -> Option<&[f32]> {
        match &self.data {
            Data::F32(v) => Some(v.as_slice()),
            Data::F32Shared(t) => t.f32_slice(),
            _ => None,
        }
    }
}

#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
fn ok(v: Value) -> Value {
    Value::Ok(Box::new(v))
}

#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
fn fail(v: Value) -> Value {
    Value::Err(Box::new(v))
}

fn value(v: OnnxValue) -> Value {
    Value::Native(Native::OnnxValue(Arc::new(v)))
}

#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
fn want_onnx(v: &Value) -> Result<&Arc<OnnxValue>, RuntimeError> {
    match v {
        Value::Native(Native::OnnxValue(t)) => Ok(t),
        other => err(format!(
            "expected an OnnxValue, found {}",
            other.type_name()
        )),
    }
}

fn want_shape(v: &Value, len: usize, what: &str) -> Result<Vec<usize>, RuntimeError> {
    let dims: Vec<usize> = crate::std_impl::want_ints(v)?
        .into_iter()
        .map(|d| {
            usize::try_from(d).map_err(|_| RuntimeError::new(format!("{what}: a dimension is {d}")))
        })
        .collect::<Result<_, _>>()?;
    let size: usize = dims.iter().product();
    if size != len {
        return err(format!(
            "{what}: {len} value(s) for the shape {dims:?}, which holds {size}"
        ));
    }
    Ok(dims)
}

/// `std.onnx.ints(values, shape)`, `std.onnx.floats(values, shape)` and
/// `std.onnx.from_tensor(t, shape?)`: the inputs of a model.
#[allow(clippy::needless_return)]
pub fn make(name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    match name {
        "from_tensor" => {
            if !(1..=2).contains(&args.len()) {
                return err("std.onnx.from_tensor takes a tensor and an optional shape");
            }
            let Value::Tensor(t) = &args[0] else {
                return err(format!(
                    "std.onnx.from_tensor: expected a Tensor, found {}",
                    args[0].type_name()
                ));
            };
            if let Some(slice) = t.f32_slice() {
                let shape = match args.len() {
                    1 => t.shape.clone(),
                    2 => want_shape(&args[1], slice.len(), "std.onnx.from_tensor")?,
                    _ => unreachable!(),
                };
                return Ok(value(OnnxValue {
                    shape,
                    data: Data::F32Shared(t.clone()),
                }));
            }
            if let Some(ints) = t.array.as_any().downcast_ref::<arrow::array::Int64Array>() {
                let data = ints.values().to_vec();
                let shape = match args.len() {
                    1 => t.shape.clone(),
                    2 => want_shape(&args[1], data.len(), "std.onnx.from_tensor")?,
                    _ => unreachable!(),
                };
                return Ok(value(OnnxValue {
                    shape,
                    data: Data::I64(Arc::new(data)),
                }));
            }
            return err(format!(
                "std.onnx.from_tensor: the tensor is {}, it has to be Tensor[f32, ..] or Tensor[i64, ..]",
                t.dtype()
            ));
        }
        "ints" => {
            let v = crate::std_impl::want_ints(&args[0])?;
            let shape = want_shape(&args[1], v.len(), "std.onnx.ints")?;
            Ok(value(OnnxValue {
                shape,
                data: Data::I64(Arc::new(v)),
            }))
        }
        "floats" => {
            let v: Vec<f32> = crate::std_impl::want_floats(&args[0])?
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let shape = want_shape(&args[1], v.len(), "std.onnx.floats")?;
            Ok(value(OnnxValue {
                shape,
                data: Data::F32(Arc::new(v)),
            }))
        }
        _ => err(format!("std.onnx has no function `{name}`")),
    }
}

/// The methods of an `OnnxValue`.
pub fn value_method(t: &OnnxValue, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    let ints = |v: Vec<i64>| Value::vec(v.into_iter().map(Value::Int).collect());
    match name {
        "shape" => Ok(ints(t.shape.iter().map(|d| *d as i64).collect())),
        "kind" => Ok(Value::str(t.kind())),
        "floats" => match t.f32_slice() {
            Some(v) => Ok(Value::vec(
                v.iter().map(|x| Value::Float(f64::from(*x))).collect(),
            )),
            None => err(format!("OnnxValue.floats: the tensor is {}", t.kind())),
        },
        "rows" => {
            let width = crate::std_impl::want_i64(&args[0])?;
            rows(t, width)
        }
        "ints" => match &t.data {
            Data::I64(v) => Ok(ints(v.to_vec())),
            Data::Bool(v) => Ok(ints(v.iter().map(|b| i64::from(*b)).collect())),
            Data::F32(_) | Data::F32Shared(_) => err("OnnxValue.ints: the tensor is float32"),
        },
        "top_k" => {
            let k = crate::std_impl::want_i64(&args[0])?;
            let normalize = crate::std_impl::want_str(&args[1])?;
            top_k(t, k, &normalize)
        }
        "take_rows" => {
            let rows = crate::std_impl::want_ints(&args[0])?;
            take_rows(t, &rows)
        }
        _ => err(format!("OnnxValue has no method `{name}`")),
    }
}

/// The contiguous f32 buffer as rows of `width` values, in row-major order. This is the native form
/// of the `out.floats()` + `slice` loop that split a `run_batch` output into feature rows (#580): the
/// values are read once from the slice the tensor already holds, with one list per row and no
/// per-element interpreter step.
fn rows(t: &OnnxValue, width: i64) -> Result<Value, RuntimeError> {
    let Some(data) = t.f32_slice() else {
        return err(format!(
            "OnnxValue.rows: the tensor is {}, it has to be float32",
            t.kind()
        ));
    };
    if width < 1 {
        return err("OnnxValue.rows: width has to be 1 or more");
    }
    let width = width as usize;
    if data.len() % width != 0 {
        return err(format!(
            "OnnxValue.rows: width {width} does not divide the {} value(s) of the tensor",
            data.len()
        ));
    }
    Ok(Value::vec(
        data.chunks(width)
            .map(|row| Value::vec(row.iter().map(|x| Value::Float(f64::from(*x))).collect()))
            .collect(),
    ))
}

/// For every vector along the last dimension, the `k` largest values and their positions, largest first (a tie goes
/// to the lower position). `normalize` is "none", "softmax" or "log_softmax", applied to each vector first.
fn top_k(t: &OnnxValue, k: i64, normalize: &str) -> Result<Value, RuntimeError> {
    let Some(data) = t.f32_slice() else {
        return err(format!(
            "OnnxValue.top_k: the tensor is {}, it has to be float32",
            t.kind()
        ));
    };
    if !matches!(normalize, "none" | "softmax" | "log_softmax") {
        return err(format!(
            "OnnxValue.top_k: normalize is `{normalize}`; it is none, softmax or log_softmax"
        ));
    }
    let width = *t.shape.last().unwrap_or(&1);
    if width == 0 || k < 1 {
        return err("OnnxValue.top_k: k has to be 1 or more, over a dimension that is not empty");
    }
    let k = (k as usize).min(width);
    let mut out = Vec::new();
    for row in data.chunks(width) {
        let (shift, log_total) = match normalize {
            "none" => (0.0f64, 0.0f64),
            _ => {
                let top = row.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x)) as f64;
                let total: f64 = row.iter().map(|x| (f64::from(*x) - top).exp()).sum();
                (top, total.ln())
            }
        };
        let mut idx: Vec<usize> = (0..width).collect();
        idx.select_nth_unstable_by(k - 1, |a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
        idx.truncate(k);
        idx.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
        let pairs = idx
            .into_iter()
            .map(|i| {
                let x = f64::from(row[i]);
                let v = match normalize {
                    "none" => x,
                    "softmax" => (x - shift - log_total).exp(),
                    _ => x - shift - log_total,
                };
                Value::Tuple(Arc::new(vec![Value::Int(i as i64), Value::Float(v)]))
            })
            .collect();
        out.push(Value::vec(pairs));
    }
    Ok(Value::vec(out))
}

/// The rows of the first dimension at `rows`, in that order (a row may come more than once).
fn take_rows(t: &OnnxValue, rows: &[i64]) -> Result<Value, RuntimeError> {
    let first = *t.shape.first().unwrap_or(&0);
    let size = t.len().checked_div(first).unwrap_or(0);
    for r in rows {
        if *r < 0 || *r as usize >= first {
            return err(format!(
                "OnnxValue.take_rows: row {r} of a tensor of {first} row(s)"
            ));
        }
    }
    fn pick<T: Clone>(v: &[T], rows: &[i64], size: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(rows.len() * size);
        for r in rows {
            let r = *r as usize;
            out.extend_from_slice(&v[r * size..(r + 1) * size]);
        }
        out
    }
    let data = match &t.data {
        Data::F32(v) => Data::F32(Arc::new(pick(v, rows, size))),
        Data::F32Shared(t) => {
            let slice = t.f32_slice().ok_or_else(|| {
                RuntimeError::new("OnnxValue.take_rows: the shared tensor is not f32")
            })?;
            Data::F32(Arc::new(pick(slice, rows, size)))
        }
        Data::I64(v) => Data::I64(Arc::new(pick(v, rows, size))),
        Data::Bool(v) => Data::Bool(Arc::new(pick(v, rows, size))),
    };
    let mut shape = t.shape.clone();
    if let Some(d) = shape.first_mut() {
        *d = rows.len();
    }
    Ok(value(OnnxValue { shape, data }))
}

/// The input budget of one default `run_batch` call: about 16 MB of f32 values. Chunking below
/// this keeps the stack and the split small; see `auto_chunk` (#581).
#[allow(dead_code)]
const CHUNK_BUDGET_FLOATS: usize = 16 * 1024 * 1024 / std::mem::size_of::<f32>();

/// The chunk size picked when `run_batch` is given no hint: rows whose f32 inputs add up to about
/// `CHUNK_BUDGET_FLOATS`, clamped to 32..=128 and never more than the batch. A 160x160x3 image is
/// 76,800 f32 values, so the budget gives 54 rows per call; a batch smaller than that stays one
/// call. This is a starting point, not a promise about a particular model: `run_batch(t, chunk)`
/// overrides it (#581).
#[allow(dead_code)]
fn auto_chunk(n_rows: usize, row_floats: usize) -> usize {
    if n_rows == 0 {
        return 1;
    }
    let ideal = (CHUNK_BUDGET_FLOATS / row_floats.max(1)).max(1);
    ideal.clamp(32, 128).min(n_rows)
}

#[cfg(test)]
mod chunk_tests {
    use super::auto_chunk;

    #[test]
    fn auto_chunk_stays_in_the_32_to_128_starting_range() {
        // A 160x160x3 image (76,800 f32 values): about 16 MB per call gives 54 rows.
        assert_eq!(auto_chunk(5000, 160 * 160 * 3), 54);
        // Tiny rows would give a huge ideal chunk; the upper bound keeps dispatch amortised.
        assert_eq!(auto_chunk(5000, 4), 128);
        // A row bigger than the whole budget falls back to the lower bound.
        assert_eq!(auto_chunk(5000, 2_000_000), 32);
    }

    #[test]
    fn auto_chunk_never_uses_more_than_the_batch() {
        assert_eq!(auto_chunk(10, 160 * 160 * 3), 10);
        assert_eq!(auto_chunk(1, 4), 1);
        assert_eq!(auto_chunk(0, 4), 1);
    }
}

#[cfg(not(any(feature = "onnx", feature = "onnx-dynamic")))]
pub use disabled::*;
#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
pub use enabled::*;

#[cfg(not(any(feature = "onnx", feature = "onnx-dynamic")))]
mod disabled {
    use super::*;

    const NEEDS: &str = "std.onnx and std.tokenize are in the telvax-onnx build of Telvax (releases `telvax-onnx-*`, image tag `-onnx`)";

    #[derive(Debug)]
    pub struct ModelVal;
    #[derive(Debug)]
    pub struct DisabledEncoding;
    impl DisabledEncoding {
        pub fn get_ids(&self) -> &[i64] {
            &[]
        }
    }
    #[derive(Debug)]
    pub struct DisabledTokenizer;
    impl DisabledTokenizer {
        pub fn encode(
            &self,
            _text: &str,
            _add_special_tokens: bool,
        ) -> Result<DisabledEncoding, RuntimeError> {
            err(NEEDS)
        }
        pub fn decode(
            &self,
            _ids: &[u32],
            _skip_special_tokens: bool,
        ) -> Result<String, RuntimeError> {
            err(NEEDS)
        }
    }
    #[derive(Debug)]
    pub struct TokenizerVal(pub DisabledTokenizer);
    #[derive(Debug)]
    pub struct EncodingVal;

    pub fn call(_name: &str, _args: &[Value]) -> Result<Value, RuntimeError> {
        err(NEEDS)
    }
    pub fn model_method(
        _m: &ModelVal,
        _name: &str,
        _args: &[Value],
    ) -> Result<Value, RuntimeError> {
        err(NEEDS)
    }
    pub fn tokenizer_method(
        _t: &TokenizerVal,
        _name: &str,
        _args: &[Value],
    ) -> Result<Value, RuntimeError> {
        err(NEEDS)
    }
    pub fn encoding_method(
        _e: &EncodingVal,
        _name: &str,
        _args: &[Value],
    ) -> Result<Value, RuntimeError> {
        err(NEEDS)
    }
}

#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
mod enabled {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    #[cfg(feature = "onnx-cuda")]
    use ort::ep::CUDA;
    #[cfg(feature = "onnx-coreml")]
    use ort::ep::CoreML;
    #[cfg(feature = "onnx-directml")]
    use ort::ep::DirectML;
    use ort::ep::ExecutionProviderDispatch;
    #[cfg(feature = "onnx-tensorrt")]
    use ort::ep::TensorRT;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::{Session, SessionInputValue};
    use ort::value::{DynValue, TensorElementType, TensorRef, ValueType};

    /// A model loaded by ONNX Runtime. `run` takes `&mut Session`, so calls on one model wait for each other; a
    /// service that needs more at once loads the model more than once.
    pub struct ModelVal {
        session: Mutex<Session>,
        inputs: Vec<(String, String, Vec<i64>)>,
        outputs: Vec<(String, String, Vec<i64>)>,
    }

    impl std::fmt::Debug for ModelVal {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "OnnxModel({} inputs, {} outputs)",
                self.inputs.len(),
                self.outputs.len()
            )
        }
    }

    #[derive(Debug)]
    pub struct TokenizerVal(pub tokenizers::Tokenizer);

    #[derive(Debug)]
    pub struct EncodingVal {
        ids: Vec<i64>,
        tokens: Vec<String>,
        offsets: Vec<(i64, i64)>,
        words: Vec<Option<i64>>,
    }

    /// The install hint used when ONNX Runtime cannot be loaded (RFC 0036).
    #[cfg(feature = "onnx-dynamic")]
    const INSTALL: &str = "run `tvpm install onnx-runtime`";

    #[cfg(feature = "onnx-dynamic")]
    use std::path::{Path, PathBuf};

    /// File names of the ONNX Runtime shared library on this platform. The versioned names are the ones
    /// `tvpm install onnx-runtime` puts under `~/.telvax/caps/<target>/onnx-runtime-<version>/`.
    #[cfg(feature = "onnx-dynamic")]
    fn library_names() -> Vec<String> {
        let v = format!("1.{}", ort::MINOR_VERSION);
        let _ = &v; // used only by the Unix library names below
        #[cfg(target_os = "linux")]
        {
            vec![
                "libonnxruntime.so".to_string(),
                "libonnxruntime.so.1".to_string(),
                format!("libonnxruntime.so.{v}"),
                format!("libonnxruntime.so.{v}.0"),
            ]
        }
        #[cfg(target_os = "macos")]
        {
            vec![
                "libonnxruntime.dylib".to_string(),
                "libonnxruntime.1.dylib".to_string(),
                format!("libonnxruntime.{v}.dylib"),
                format!("libonnxruntime.{v}.0.dylib"),
            ]
        }
        #[cfg(target_os = "windows")]
        {
            vec!["onnxruntime.dll".to_string()]
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            let _ = v;
            Vec::new()
        }
    }

    /// Every path tried, in order: an explicit `TELVAX_CAP_PATH` (a library or a directory) first, then the
    /// per-target capability directory installed by `tvpm`.
    /// Add the canonical library names plus any versioned library a capability package installed. A
    /// capability is versioned (for example `libonnxruntime.so.1.32.0`) while `ort` only names the minor
    /// version it was built for, so scanning the directory keeps installed packages discoverable.
    #[cfg(feature = "onnx-dynamic")]
    fn collect_library_paths(dir: &Path, names: &[String], paths: &mut Vec<PathBuf>) {
        let mut add = |p: PathBuf| {
            if !paths.contains(&p) {
                paths.push(p);
            }
        };
        for name in names {
            add(dir.join(name));
        }
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut found: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name().is_some_and(|n| {
                            let s = n.to_string_lossy();
                            s.starts_with("libonnxruntime") || s.starts_with("onnxruntime")
                        })
                })
                .collect();
            found.sort();
            for p in found {
                add(p);
            }
        }
    }

    /// Every path tried, in order: an explicit `TELVAX_CAP_PATH` (a library or a directory) first, then the
    /// per-target capability directory installed by `tvpm`.
    #[cfg(feature = "onnx-dynamic")]
    fn library_paths() -> Vec<PathBuf> {
        let names = library_names();
        let mut paths: Vec<PathBuf> = Vec::new();
        if let Some(explicit) = std::env::var_os("TELVAX_CAP_PATH")
            && !explicit.is_empty()
        {
            let p = PathBuf::from(explicit);
            if p.is_dir() {
                collect_library_paths(&p, &names, &mut paths);
            } else if !paths.contains(&p) {
                paths.push(p);
            }
        }
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            let target = PathBuf::from(home)
                .join(".telvax")
                .join("caps")
                .join(env!("TELVAX_TARGET"));
            // The version ort was built for comes first; another installed version is still tried, and ort
            // checks the library's minor version itself before accepting it.
            let mut dirs = vec![target.join(format!("onnx-runtime-1.{}.0", ort::MINOR_VERSION))];
            if let Ok(entries) = std::fs::read_dir(&target) {
                let mut other: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .is_some_and(|n| n.to_string_lossy().starts_with("onnx-runtime-"))
                    })
                    .collect();
                other.sort();
                dirs.extend(other);
            }
            for dir in dirs {
                collect_library_paths(&dir, &names, &mut paths);
            }
        }
        paths
    }

    #[cfg(feature = "onnx-dynamic")]
    fn start(path: &Path) -> Result<ort::environment::Environment, String> {
        ort::init_from(path)
            .map_err(|e| e.to_string())?
            .with_name("telvax")
            .build()
            .map_err(|e| e.to_string())
    }

    #[cfg(not(feature = "onnx-dynamic"))]
    fn start() -> Result<ort::environment::Environment, String> {
        ort::init()
            .with_name("telvax")
            .build()
            .map_err(|e| e.to_string())
    }

    /// Start the environment once. A failure is *not* cached, so installing the capability while the process
    /// is alive (or fixing `TELVAX_CAP_PATH`) is picked up by the next call; a successful load is cached and
    /// guarded by a mutex so concurrent callers cannot race on ort's global API.
    fn environment() -> Result<&'static ort::environment::Environment, RuntimeError> {
        static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
        if let Some(env) = ENV.get() {
            return Ok(env);
        }
        static LOCK: Mutex<()> = Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(env) = ENV.get() {
            return Ok(env);
        }

        #[cfg(feature = "onnx-dynamic")]
        {
            let paths = library_paths();
            let mut last = String::new();
            for path in &paths {
                match start(path) {
                    Ok(env) => {
                        let _ = ENV.set(env);
                        return Ok(ENV.get().expect("the environment was just set"));
                    }
                    Err(e) => last = e,
                }
            }
            let searched = paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let mut message = format!(
                "std.onnx: ONNX Runtime is not installed; {INSTALL}. Searched: [{searched}]"
            );
            if !last.is_empty() {
                message.push_str(&format!("; last error: {last}"));
            }
            err(message)
        }

        #[cfg(not(feature = "onnx-dynamic"))]
        {
            let env = start()
                .map_err(|e| RuntimeError::new(format!("ONNX Runtime did not start: {e}")))?;
            let _ = ENV.set(env);
            Ok(ENV.get().expect("the environment was just set"))
        }
    }

    fn describe(t: &ValueType) -> (String, Vec<i64>) {
        match t {
            ValueType::Tensor { ty, shape, .. } => (
                format!("{ty:?}").to_lowercase(),
                shape.iter().copied().collect(),
            ),
            other => (format!("{other:?}"), Vec::new()),
        }
    }

    pub fn call(name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
        match name {
            "std::tokenize::encode_batch" => {
                // Batch encode with padding/truncation, como `AutoTokenizer(texts, padding=True,
                // truncation=True, max_length=L)` (#697): devolve `(input_ids, attention_mask)`
                // como `Tensor[i64, N, L]` prontos para `std.onnx.from_tensor` com eixos dinâmicos.
                if !(3..=4).contains(&args.len()) {
                    return err(
                        "std.tokenize.encode_batch takes a Tokenizer, a List[Text], max_length and an optional pad_to_max",
                    );
                }
                let Value::Native(Native::Tokenizer(t)) = &args[0] else {
                    return err(format!(
                        "std.tokenize.encode_batch: argument 1 must be a Tokenizer, found {}",
                        args[0].type_name()
                    ));
                };
                let Value::Vec(texts) = &args[1] else {
                    return err("std.tokenize.encode_batch: argument 2 must be a List[Text]");
                };
                let max_length = match args[2] {
                    Value::Int(i) if i > 0 => i as usize,
                    _ => {
                        return err("std.tokenize.encode_batch: max_length must be a positive Int");
                    }
                };
                let pad_to_max = match args.get(3) {
                    Some(Value::Bool(b)) => *b,
                    None => true,
                    Some(_) => return err("std.tokenize.encode_batch: pad_to_max must be a Bool"),
                };
                let mut text_strs = Vec::new();
                for v in texts.snapshot() {
                    text_strs.push(crate::std_impl::want_str(&v)?.to_string());
                }
                let refs: Vec<&str> = text_strs.iter().map(|s| s.as_str()).collect();
                let mut tok = (*t.0).clone();
                tok.with_truncation(Some(tokenizers::TruncationParams {
                    max_length,
                    ..Default::default()
                }))
                .map_err(|e| RuntimeError::new(format!("cannot configure truncation: {e}")))?;
                let pad_id = tok.token_to_id("[PAD]").unwrap_or(0);
                tok.with_padding(Some(tokenizers::PaddingParams {
                    strategy: tokenizers::PaddingStrategy::BatchLongest,
                    direction: tokenizers::PaddingDirection::Right,
                    pad_to_multiple_of: None,
                    pad_id,
                    pad_type_id: 0,
                    pad_token: "[PAD]".to_string(),
                }));
                let encodings = tok
                    .encode_batch(refs, true)
                    .map_err(|e| RuntimeError::new(format!("cannot encode the batch: {e}")))?;
                let n = encodings.len();
                let width = if pad_to_max {
                    max_length
                } else {
                    encodings
                        .iter()
                        .map(|e| e.get_ids().len())
                        .max()
                        .unwrap_or(0)
                        .min(max_length)
                };
                let mut input_ids = vec![0_i64; n * width];
                let mut attention_mask = vec![0_i64; n * width];
                for (i, e) in encodings.iter().enumerate() {
                    for (j, &id) in e.get_ids().iter().take(width).enumerate() {
                        input_ids[i * width + j] = i64::from(id);
                    }
                    // `encode_batch` já aplica padding ao próprio Encoding: o mask real vem
                    // de `get_attention_mask()`, não do comprimento de `get_ids()`.
                    for (j, &m) in e.get_attention_mask().iter().take(width).enumerate() {
                        attention_mask[i * width + j] = i64::from(m);
                    }
                }
                Ok(Value::Tuple(Arc::new(vec![
                    Value::Tensor(Arc::new(TensorVal::from_i64(vec![n, width], input_ids))),
                    Value::Tensor(Arc::new(TensorVal::from_i64(
                        vec![n, width],
                        attention_mask,
                    ))),
                ])))
            }
            "std::onnx::load" => {
                if !(1..=2).contains(&args.len()) {
                    return Ok(fail(Value::str(format!(
                        "std.onnx.load takes a path and an optional provider, found {} argument(s)",
                        args.len()
                    ))));
                }
                let path = crate::std_impl::want_str(&args[0])?.to_string();
                let provider = if args.len() == 2 {
                    crate::std_impl::want_str(&args[1])?.to_string()
                } else {
                    "cpu".to_string()
                };
                // Check the capability first: a missing library is an Err naming the install command,
                // not a "cannot load the model" message about a file that was never opened.
                let env = environment()?;
                let mut eps: Vec<ExecutionProviderDispatch> = Vec::new();
                match provider.as_str() {
                    "cpu" => {}
                    #[cfg(feature = "onnx-cuda")]
                    "cuda" => eps.push(CUDA::default().build()),
                    #[cfg(feature = "onnx-tensorrt")]
                    "tensorrt" => eps.push(TensorRT::default().build()),
                    #[cfg(feature = "onnx-directml")]
                    "directml" => eps.push(DirectML::default().build()),
                    #[cfg(feature = "onnx-coreml")]
                    "coreml" => eps.push(CoreML::default().build()),
                    other => {
                        let mut names = vec!["cpu"];
                        #[cfg(feature = "onnx-cuda")]
                        names.push("cuda");
                        #[cfg(feature = "onnx-tensorrt")]
                        names.push("tensorrt");
                        #[cfg(feature = "onnx-directml")]
                        names.push("directml");
                        #[cfg(feature = "onnx-coreml")]
                        names.push("coreml");
                        return Ok(fail(Value::str(format!(
                            "std.onnx.load: provider `{other}` is not in this build; available: {}",
                            names.join(", ")
                        ))));
                    }
                }
                let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
                let built = (|| -> Result<Session, String> {
                    let b = Session::builder(env).map_err(|e| e.to_string())?;
                    let mut b = b
                        .with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| e.to_string())?
                        .with_intra_threads(threads)
                        .map_err(|e| e.to_string())?;
                    if !eps.is_empty() {
                        b = b.with_execution_providers(eps).map_err(|e| e.to_string())?;
                    }
                    b.commit_from_file(&*path).map_err(|e| e.to_string())
                })();
                Ok(match built {
                    Ok(session) => {
                        let io = |outlets: &[ort::value::Outlet]| {
                            outlets
                                .iter()
                                .map(|o| {
                                    let (ty, shape) = describe(o.dtype());
                                    (o.name().to_string(), ty, shape)
                                })
                                .collect()
                        };
                        let (inputs, outputs) = (io(session.inputs()), io(session.outputs()));
                        ok(Value::Native(Native::OnnxModel(Arc::new(ModelVal {
                            session: Mutex::new(session),
                            inputs,
                            outputs,
                        }))))
                    }
                    Err(e) => fail(Value::str(format!("cannot load the model {path}: {e}"))),
                })
            }
            "std::onnx::providers" => {
                // The capability has to be present: an empty list would make a health check look healthy
                // on a machine with no ONNX Runtime at all.
                let _env = environment()?;
                let mut names = vec!["cpu".to_string()];
                #[cfg(feature = "onnx-cuda")]
                names.push("cuda".to_string());
                #[cfg(feature = "onnx-tensorrt")]
                names.push("tensorrt".to_string());
                #[cfg(feature = "onnx-directml")]
                names.push("directml".to_string());
                #[cfg(feature = "onnx-coreml")]
                names.push("coreml".to_string());
                Ok(Value::vec(
                    names.iter().map(|n| Value::str(n.as_str())).collect(),
                ))
            }
            "std::tokenize::load" => {
                let path = crate::std_impl::want_str(&args[0])?;
                Ok(match tokenizers::Tokenizer::from_file(&*path) {
                    Ok(t) => ok(Value::Native(Native::Tokenizer(Arc::new(TokenizerVal(t))))),
                    Err(e) => fail(Value::str(format!("cannot read the tokenizer {path}: {e}"))),
                })
            }
            "std::tokenize::sentencepiece" => {
                let (model, vocab) = (
                    crate::std_impl::want_str(&args[0])?,
                    crate::std_impl::want_str(&args[1])?,
                );
                Ok(match sentencepiece(&model, &vocab) {
                    Ok(t) => ok(Value::Native(Native::Tokenizer(Arc::new(TokenizerVal(t))))),
                    Err(e) => fail(Value::str(e)),
                })
            }
            _ => err(format!("no function `{name}`")),
        }
    }

    /// A unigram tokenizer from a SentencePiece model (`source.spm`) and the vocabulary of the model (`vocab.json`), as
    /// Marian ships them: the pieces and their scores come from the `.spm`, the ids from `vocab.json` (Marian numbers
    /// the pieces its own way), and `</s>` is added at the end, as `MarianTokenizer` does.
    fn sentencepiece(model: &str, vocab: &str) -> Result<tokenizers::Tokenizer, String> {
        use tokenizers::models::unigram::Unigram;
        let bytes = std::fs::read(model).map_err(|e| format!("cannot read {model}: {e}"))?;
        let pieces =
            spm_pieces(&bytes).map_err(|e| format!("{model} is not a SentencePiece model: {e}"))?;
        let ids: std::collections::HashMap<String, u32> = serde_json::from_slice(
            &std::fs::read(vocab).map_err(|e| format!("cannot read {vocab}: {e}"))?,
        )
        .map_err(|e| format!("{vocab} is not a vocabulary: {e}"))?;
        let unk = ids.get("<unk>").copied().unwrap_or(1);
        // The unigram model of the tokenizers crate numbers pieces by position: lay them out by their Marian id.
        let size = ids.values().max().map_or(0, |m| *m as usize + 1);
        let mut vocab_scores = vec![("<unused>".to_string(), -1e9f64); size];
        for (piece, score) in &pieces {
            if let Some(id) = ids.get(piece) {
                vocab_scores[*id as usize] = (piece.clone(), *score);
            }
        }
        for (piece, id) in &ids {
            if vocab_scores[*id as usize].0 == "<unused>" {
                vocab_scores[*id as usize] = (piece.clone(), -1e9);
            }
        }
        let unigram =
            Unigram::from(vocab_scores, Some(unk as usize), true).map_err(|e| e.to_string())?;
        let mut t = tokenizers::Tokenizer::new(unigram);
        t.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::metaspace::Metaspace::default(),
        ));
        t.with_decoder(Some(tokenizers::decoders::metaspace::Metaspace::default()));
        let eos = ids.get("</s>").copied().unwrap_or(0);
        let post = tokenizers::processors::template::TemplateProcessing::builder()
            .try_single("$A </s>")
            .and_then(|b| {
                b.special_tokens(vec![("</s>", eos)])
                    .build()
                    .map_err(|e| e.to_string())
            })
            .map_err(|e| e.to_string())?;
        t.with_post_processor(Some(post));
        Ok(t)
    }

    /// The pieces and scores of a SentencePiece `ModelProto` (field 1, repeated `SentencePiece` with `piece` = 1 and
    /// `score` = 2), read from the protobuf bytes.
    fn spm_pieces(b: &[u8]) -> Result<Vec<(String, f64)>, String> {
        fn varint(b: &[u8], i: &mut usize) -> Result<u64, String> {
            let (mut v, mut s) = (0u64, 0);
            loop {
                let byte = *b.get(*i).ok_or("truncated")?;
                *i += 1;
                v |= u64::from(byte & 0x7f) << s;
                if byte & 0x80 == 0 {
                    return Ok(v);
                }
                s += 7;
            }
        }
        fn skip(b: &[u8], i: &mut usize, wire: u64) -> Result<(), String> {
            match wire {
                0 => varint(b, i).map(|_| ()),
                1 => {
                    *i += 8;
                    Ok(())
                }
                2 => {
                    let n = varint(b, i)? as usize;
                    *i += n;
                    Ok(())
                }
                5 => {
                    *i += 4;
                    Ok(())
                }
                _ => Err(format!("wire type {wire}")),
            }
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            let key = varint(b, &mut i)?;
            let (field, wire) = (key >> 3, key & 7);
            if field == 1 && wire == 2 {
                let n = varint(b, &mut i)? as usize;
                let end = i + n;
                let (mut piece, mut score) = (String::new(), 0f64);
                while i < end {
                    let k = varint(b, &mut i)?;
                    match (k >> 3, k & 7) {
                        (1, 2) => {
                            let m = varint(b, &mut i)? as usize;
                            piece = String::from_utf8_lossy(&b[i..i + m]).into_owned();
                            i += m;
                        }
                        (2, 5) => {
                            score = f64::from(f32::from_le_bytes(
                                b[i..i + 4].try_into().map_err(|_| "score")?,
                            ));
                            i += 4;
                        }
                        (_, w) => skip(b, &mut i, w)?,
                    }
                }
                out.push((piece, score));
            } else {
                skip(b, &mut i, wire)?;
            }
        }
        Ok(out)
    }

    fn io_list(io: &[(String, String, Vec<i64>)]) -> Value {
        Value::vec(
            io.iter()
                .map(|(n, t, s)| {
                    Value::Tuple(Arc::new(vec![
                        Value::str(n.as_str()),
                        Value::str(t.as_str()),
                        Value::vec(s.iter().map(|d| Value::Int(*d)).collect()),
                    ]))
                })
                .collect(),
        )
    }

    /// An ONNX Runtime input that borrows the value's buffer: no element is copied here. The
    /// returned value keeps a reference to `v`'s data, so `v` has to live until `session.run`.
    fn to_ort<'a>(v: &'a OnnxValue) -> Result<SessionInputValue<'a>, RuntimeError> {
        let shape: Vec<i64> = v.shape.iter().map(|d| *d as i64).collect();
        let made = |e: ort::Error| {
            RuntimeError::new(format!("OnnxModel.run: an input could not be made: {e}"))
        };
        let input = match &v.data {
            Data::F32(d) => TensorRef::from_array_view((shape.clone(), d.as_slice()))
                .map(SessionInputValue::from)
                .map_err(made)?,
            Data::F32Shared(t) => {
                let Some(slice) = t.f32_slice() else {
                    return err("OnnxModel.run: the shared tensor is not float32");
                };
                TensorRef::from_array_view((shape.clone(), slice))
                    .map(SessionInputValue::from)
                    .map_err(made)?
            }
            Data::I64(d) => TensorRef::from_array_view((shape.clone(), d.as_slice()))
                .map(SessionInputValue::from)
                .map_err(made)?,
            Data::Bool(d) => TensorRef::from_array_view((shape, d.as_slice()))
                .map(SessionInputValue::from)
                .map_err(made)?,
        };
        Ok(input)
    }

    fn from_ort(name: &str, v: &DynValue) -> Result<OnnxValue, String> {
        let ValueType::Tensor { ty, .. } = v.dtype() else {
            return Err(format!("the output {name} is not a tensor"));
        };
        let shape_of = |s: &ort::value::Shape| s.iter().map(|d| *d as usize).collect::<Vec<_>>();
        match ty {
            TensorElementType::Float32 => {
                let (s, d) = v.try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
                Ok(OnnxValue {
                    shape: shape_of(s),
                    data: Data::F32(Arc::new(d.to_vec())),
                })
            }
            TensorElementType::Int64 => {
                let (s, d) = v.try_extract_tensor::<i64>().map_err(|e| e.to_string())?;
                Ok(OnnxValue {
                    shape: shape_of(s),
                    data: Data::I64(Arc::new(d.to_vec())),
                })
            }
            TensorElementType::Bool => {
                let (s, d) = v.try_extract_tensor::<bool>().map_err(|e| e.to_string())?;
                Ok(OnnxValue {
                    shape: shape_of(s),
                    data: Data::Bool(Arc::new(d.to_vec())),
                })
            }
            other => Err(format!(
                "the output {name} is {other:?}; float32, int64 and bool are supported"
            )),
        }
    }

    /// Join the first output of consecutive chunks along the first dimension, so a chunked
    /// `run_batch` gives the same rows in the same order as one call over the whole batch (#581).
    #[allow(clippy::items_after_test_module)]
    fn concat_outputs(values: &[OnnxValue]) -> Result<OnnxValue, RuntimeError> {
        let Some(first) = values.first() else {
            return err("OnnxModel.run_batch: the model produced no output");
        };
        if first.shape.is_empty() {
            return err("OnnxModel.run_batch: the output has no batch dimension");
        }
        let data = match &first.data {
            Data::F32(_) | Data::F32Shared(_) => {
                let mut joined = Vec::new();
                for v in values {
                    let Some(s) = v.f32_slice() else {
                        return err("OnnxModel.run_batch: a chunk output is not float32");
                    };
                    joined.extend_from_slice(s);
                }
                Data::F32(Arc::new(joined))
            }
            Data::I64(_) => {
                let mut joined = Vec::new();
                for v in values {
                    let Data::I64(s) = &v.data else {
                        return err("OnnxModel.run_batch: chunk outputs have different types");
                    };
                    joined.extend_from_slice(s);
                }
                Data::I64(Arc::new(joined))
            }
            Data::Bool(_) => {
                let mut joined = Vec::new();
                for v in values {
                    let Data::Bool(s) = &v.data else {
                        return err("OnnxModel.run_batch: chunk outputs have different types");
                    };
                    joined.extend_from_slice(s);
                }
                Data::Bool(Arc::new(joined))
            }
        };
        let mut shape = first.shape.clone();
        if let Some(d) = shape.first_mut() {
            *d = values
                .iter()
                .map(|v| v.shape.first().copied().unwrap_or(0))
                .sum();
        }
        Ok(OnnxValue { shape, data })
    }

    #[cfg(test)]
    #[allow(clippy::items_after_test_module)]
    mod concat_tests {
        use super::*;

        #[test]
        fn chunk_outputs_join_back_into_one_value() {
            let a = OnnxValue {
                shape: vec![2, 2],
                data: Data::F32(Arc::new(vec![1.0, 2.0, 3.0, 4.0])),
            };
            let b = OnnxValue {
                shape: vec![1, 2],
                data: Data::F32(Arc::new(vec![5.0, 6.0])),
            };
            let joined = concat_outputs(&[a, b]).expect("concat should work");
            assert_eq!(joined.shape, vec![3, 2]);
            assert_eq!(joined.f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }

        #[test]
        fn chunk_outputs_keep_int_and_bool_data() {
            let a = OnnxValue {
                shape: vec![2],
                data: Data::I64(Arc::new(vec![1, 2])),
            };
            let b = OnnxValue {
                shape: vec![1],
                data: Data::I64(Arc::new(vec![3])),
            };
            let joined = concat_outputs(&[a, b]).expect("concat should work");
            assert_eq!(joined.shape, vec![3]);
            assert!(matches!(&joined.data, Data::I64(v) if v.as_slice() == [1, 2, 3]));

            let a = OnnxValue {
                shape: vec![1],
                data: Data::Bool(Arc::new(vec![true])),
            };
            let b = OnnxValue {
                shape: vec![1],
                data: Data::Bool(Arc::new(vec![false])),
            };
            let joined = concat_outputs(&[a, b]).expect("concat should work");
            assert!(matches!(&joined.data, Data::Bool(v) if v.as_slice() == [true, false]));
        }
    }

    pub fn model_method(m: &ModelVal, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
        match name {
            "inputs" => Ok(io_list(&m.inputs)),
            "outputs" => Ok(io_list(&m.outputs)),
            "run" => {
                let Value::Map(map) = &args[0] else {
                    return err("OnnxModel.run takes a Map[Text, OnnxValue]");
                };
                let entries = map.entries();
                let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::new();
                for (k, v) in &entries {
                    let crate::value::MapKey::Str(key) = k else {
                        return err("OnnxModel.run: the names of the inputs are Text");
                    };
                    // `entries` lives until after the run; the inputs borrow the buffers of its
                    // OnnxValues, so no element is copied on the way into ONNX Runtime.
                    let onnx = want_onnx(v)?;
                    inputs.push((key.to_string(), to_ort(onnx)?));
                }
                let mut session = m.session.lock().unwrap_or_else(|e| e.into_inner());
                let ran = session.run(inputs);
                Ok(match ran {
                    Ok(outputs) => {
                        let mut pairs = Vec::new();
                        for (name, v) in outputs.iter() {
                            match from_ort(name, &v) {
                                Ok(t) => pairs
                                    .push((crate::value::MapKey::Str(Arc::from(name)), value(t))),
                                Err(e) => return Ok(fail(Value::str(e))),
                            }
                        }
                        ok(Value::map(pairs))
                    }
                    Err(e) => fail(Value::str(format!("the model failed: {e}"))),
                })
            }
            "run_batch" => {
                // A batch is one or more ONNX Runtime calls over consecutive rows of the tensor.
                // The output rows keep the order of the images that made them whichever chunk was
                // used (#581).
                let Value::Tensor(t) = &args[0] else {
                    return err(format!(
                        "OnnxModel.run_batch takes a Tensor[f32, ..], found {}",
                        args[0].type_name()
                    ));
                };
                let Some(slice) = t.f32_slice() else {
                    return err(format!(
                        "OnnxModel.run_batch: the tensor is {}, it has to be Tensor[f32, ..]",
                        t.dtype()
                    ));
                };
                let n_rows = t.shape.first().copied().unwrap_or(0);
                let row_floats: usize = t.shape.iter().skip(1).product();
                if n_rows.saturating_mul(row_floats) != slice.len() {
                    return err(format!(
                        "OnnxModel.run_batch: the tensor has {} shape and {} value(s)",
                        t.shape
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(", "),
                        slice.len()
                    ));
                }
                let chunk = match args.get(1) {
                    None => auto_chunk(n_rows, row_floats),
                    Some(v) => {
                        let c = crate::std_impl::want_i64(v)?;
                        if c < 0 {
                            return err(
                                "OnnxModel.run_batch: chunk is 0 for one call, or a positive number of rows",
                            );
                        }
                        if c == 0 {
                            n_rows
                        } else {
                            (c as usize).min(n_rows)
                        }
                    }
                };
                let Some((name, _, _)) = m.inputs.first() else {
                    return err("OnnxModel.run_batch: the model has no input");
                };
                let mut session = m.session.lock().unwrap_or_else(|e| e.into_inner());
                if chunk >= n_rows {
                    // The whole batch in one call: the fastest path for a small batch.
                    let shape: Vec<i64> = t.shape.iter().map(|d| *d as i64).collect();
                    let input = TensorRef::from_array_view((shape, slice))
                        .map_err(|e| RuntimeError::new(format!("OnnxModel.run_batch: {e}")))?;
                    Ok(
                        match session.run(vec![(name.clone(), SessionInputValue::from(input))]) {
                            Ok(outputs) => match outputs.iter().next() {
                                Some((name, v)) => match from_ort(name, &v) {
                                    Ok(t) => ok(value(t)),
                                    Err(e) => fail(Value::str(e)),
                                },
                                None => fail(Value::str(
                                    "OnnxModel.run_batch: the model produced no output",
                                )),
                            },
                            Err(e) => fail(Value::str(format!("the model failed: {e}"))),
                        },
                    )
                } else {
                    // Consecutive chunks, one call each; their first outputs are joined back into
                    // one value so the caller sees the same result as a single call.
                    let mut outputs = Vec::new();
                    for start in (0..n_rows).step_by(chunk) {
                        let end = (start + chunk).min(n_rows);
                        let part = &slice[start * row_floats..end * row_floats];
                        let mut shape = t.shape.clone();
                        if let Some(d) = shape.first_mut() {
                            *d = end - start;
                        }
                        let shape: Vec<i64> = shape.iter().map(|d| *d as i64).collect();
                        let input = TensorRef::from_array_view((shape, part))
                            .map_err(|e| RuntimeError::new(format!("OnnxModel.run_batch: {e}")))?;
                        match session.run(vec![(name.clone(), SessionInputValue::from(input))]) {
                            Ok(ran) => match ran.iter().next() {
                                Some((out_name, v)) => match from_ort(out_name, &v) {
                                    Ok(out) => outputs.push(out),
                                    Err(e) => return Ok(fail(Value::str(e))),
                                },
                                None => {
                                    return Ok(fail(Value::str(
                                        "OnnxModel.run_batch: the model produced no output",
                                    )));
                                }
                            },
                            Err(e) => {
                                return Ok(fail(Value::str(format!("the model failed: {e}"))));
                            }
                        }
                    }
                    Ok(match concat_outputs(&outputs) {
                        Ok(out) => ok(value(out)),
                        Err(e) => fail(Value::str(e.to_string())),
                    })
                }
            }
            _ => err(format!("OnnxModel has no method `{name}`")),
        }
    }

    pub fn tokenizer_method(
        t: &TokenizerVal,
        name: &str,
        args: &[Value],
    ) -> Result<Value, RuntimeError> {
        match name {
            "encode" => {
                let text = crate::std_impl::want_str(&args[0])?;
                Ok(match t.0.encode(&*text, true) {
                    Ok(e) => {
                        // Character offsets, as spaCy's start_char and end_char: the tokenizer gives bytes.
                        let chars: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
                        let to_char = |b: usize| chars.partition_point(|x| *x < b) as i64;
                        ok(Value::Native(Native::Encoding(Arc::new(EncodingVal {
                            ids: e.get_ids().iter().map(|i| i64::from(*i)).collect(),
                            tokens: e.get_tokens().to_vec(),
                            offsets: e
                                .get_offsets()
                                .iter()
                                .map(|(a, b)| (to_char(*a), to_char(*b)))
                                .collect(),
                            words: e.get_word_ids().iter().map(|w| w.map(i64::from)).collect(),
                        }))))
                    }
                    Err(e) => fail(Value::str(format!("cannot encode the text: {e}"))),
                })
            }
            "decode" => {
                let ids: Vec<u32> = crate::std_impl::want_ints(&args[0])?
                    .into_iter()
                    .map(|i| i as u32)
                    .collect();
                let skip = crate::std_impl::want_bool(&args[1])?;
                Ok(match t.0.decode(&ids, skip) {
                    Ok(s) => ok(Value::str(s)),
                    Err(e) => fail(Value::str(format!("cannot decode the ids: {e}"))),
                })
            }
            "id_of" => {
                let token = crate::std_impl::want_str(&args[0])?;
                Ok(Value::option(
                    t.0.token_to_id(&token).map(|i| Value::Int(i64::from(i))),
                ))
            }
            _ => err(format!("Tokenizer has no method `{name}`")),
        }
    }

    pub fn encoding_method(
        e: &EncodingVal,
        name: &str,
        _args: &[Value],
    ) -> Result<Value, RuntimeError> {
        Ok(match name {
            "ids" => Value::vec(e.ids.iter().map(|i| Value::Int(*i)).collect()),
            "tokens" => Value::vec(e.tokens.iter().map(|t| Value::str(t.as_str())).collect()),
            "offsets" => Value::vec(
                e.offsets
                    .iter()
                    .map(|(a, b)| Value::Tuple(Arc::new(vec![Value::Int(*a), Value::Int(*b)])))
                    .collect(),
            ),
            "words" => Value::vec(
                e.words
                    .iter()
                    .map(|w| Value::option(w.map(Value::Int)))
                    .collect(),
            ),
            _ => return err(format!("Encoding has no method `{name}`")),
        })
    }
}
