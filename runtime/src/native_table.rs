//! C ABI for the native backend's table operations.
//!
//! Generated code never sees a Rust type: a table is an opaque pointer to a heap box holding an
//! `Arc<Value>`. Every operation borrows its input handles and returns a fresh output handle, so a
//! handle may be used more than once. [`tv_nt_drop`] takes the box's `Option`, which makes dropping
//! the same pointer twice a no-op; the lowering drops the handles it created at every return after
//! cloning any handle that escapes as the function's result.
//!
//! The operations call the very same `std::table` implementation the interpreter uses, so null
//! handling, `Date`/`Timestamp` parsing and error messages are identical by construction. The
//! expensive `describe() -> to_json()` scan is the exception: [`fast_summary`] uses Arrow's row
//! converter to find distinct cells and formats only those, instead of building and sorting a
//! string for every cell of every row.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::slice;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};
use serde_json::Value as Json;
use telvax_hir::hir::{Program, StructDef};
use telvax_hir::{Prim, Ty};

use crate::show::{TypeEnv, show};
use crate::table::{cell, frame_summary};
use crate::value::{TableVal, Value};
use crate::{Interp, RuntimeError};

thread_local! {
    /// The last error of a table ABI call, as a NUL-terminated message.
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_error(e: impl std::fmt::Display) {
    let mut msg = e.to_string().into_bytes();
    msg.push(0);
    LAST_ERROR.with(|l| *l.borrow_mut() = msg);
}

/// A heap handle. `value` is taken on the first drop, so a duplicate pointer is harmless.
struct Handle {
    value: Option<Arc<Value>>,
}

fn into_handle(v: Value) -> *mut c_void {
    Box::into_raw(Box::new(Handle {
        value: Some(Arc::new(v)),
    })) as *mut c_void
}

/// # Safety: `h` must be a live handle pointer returned by this module.
unsafe fn borrow(h: *const c_void) -> Result<Value, RuntimeError> {
    if h.is_null() {
        return Err(RuntimeError::new("null table handle"));
    }
    // SAFETY: guaranteed by the caller.
    let boxed = unsafe { &*(h as *const Handle) };
    boxed
        .value
        .as_ref()
        .map(|v| (**v).clone())
        .ok_or_else(|| RuntimeError::new("table handle was already dropped"))
}

fn bytes<'a>(p: *const u8, n: usize) -> &'a [u8] {
    if p.is_null() {
        &[]
    } else {
        // SAFETY: generated code passes pointers to string globals of exactly `n` bytes.
        unsafe { slice::from_raw_parts(p, n) }
    }
}

fn text(p: *const u8, n: usize) -> String {
    String::from_utf8_lossy(bytes(p, n)).into_owned()
}

// ---- schemas --------------------------------------------------------------------------------

/// Parse the JSON schema list emitted by the lowering. `?` on a type means nullable.
fn parse_schemas(s: &str) -> Result<Vec<StructDef>, RuntimeError> {
    let list: Vec<serde_json::Value> = serde_json::from_str(s)
        .map_err(|e| RuntimeError::new(format!("invalid native table schemas: {e}")))?;
    let mut out = Vec::new();
    for entry in list {
        let name = entry["name"]
            .as_str()
            .ok_or_else(|| RuntimeError::new("schema has no name"))?;
        let fields = entry["fields"]
            .as_array()
            .ok_or_else(|| RuntimeError::new("schema has no fields"))?;
        let mut parsed = Vec::new();
        for f in fields {
            let pair = f
                .as_array()
                .ok_or_else(|| RuntimeError::new("invalid schema field"))?;
            let n = pair[0]
                .as_str()
                .ok_or_else(|| RuntimeError::new("invalid field name"))?;
            let t = pair[1]
                .as_str()
                .ok_or_else(|| RuntimeError::new("invalid field type"))?;
            let optional = t.ends_with('?');
            let t = t.trim_end_matches('?');
            let prim = Prim::from_name(t)
                .ok_or_else(|| RuntimeError::new(format!("unknown column type `{t}`")))?;
            let ty = Ty::Prim(prim);
            parsed.push((
                n.to_string(),
                if optional {
                    Ty::Option(Box::new(ty))
                } else {
                    ty
                },
            ));
        }
        out.push(StructDef {
            name: name.to_string(),
            name_span: 0..0,
            is_pub: true,
            fields: parsed,
            defaults: Vec::new(),
            span: 0..0,
        });
    }
    Ok(out)
}

fn interp_for(schemas: &str) -> Result<Interp, RuntimeError> {
    let program = Program {
        imports: Vec::new(),
        import_spans: Vec::new(),
        structs: parse_schemas(schemas)?,
        enums: Vec::new(),
        globals: Vec::new(),
        fns: Vec::new(),
        serve: Vec::new(),
        on_start: Vec::new(),
        on_error: Vec::new(),
        middleware: Vec::new(),
        serve_env: Vec::new(),
    };
    Interp::new(program)
}

// ---- arguments ------------------------------------------------------------------------------

fn json_value(j: &Json) -> Result<Value, RuntimeError> {
    Ok(match j {
        Json::String(s) => Value::str(s.clone()),
        Json::Number(n) => match n.as_i64() {
            Some(i) => Value::Int(i),
            None => Value::Float(n.as_f64().unwrap_or(f64::NAN)),
        },
        Json::Bool(b) => Value::Bool(*b),
        Json::Null => Value::Unit,
        Json::Array(a) => Value::vec(a.iter().map(json_value).collect::<Result<_, _>>()?),
        other => {
            return Err(RuntimeError::new(format!(
                "unsupported native table argument `{other}`"
            )));
        }
    })
}

fn result_ty(name: &str, schemas: &str) -> Result<Ty, RuntimeError> {
    Ok(match name {
        "#frame" => Ty::Frame,
        "#unit" => Ty::Unit,
        other => {
            let i: usize = other
                .parse()
                .map_err(|_| RuntimeError::new(format!("invalid result `{other}`")))?;
            let defs = parse_schemas(schemas)?;
            let def = defs
                .get(i)
                .ok_or_else(|| RuntimeError::new("result schema is out of range"))?;
            Ty::Table(def.name.clone())
        }
    })
}

// ---- describe -------------------------------------------------------------------------------

/// The same JSON as `frame_summary`, but distinct cells are found with Arrow's row encoding
/// instead of formatting and sorting one string per cell. `frame_summary` and this function are
/// compared by the differential tests.
fn fast_summary(t: &TableVal) -> Json {
    summarize(&t.batch)
}

fn summarize(batch: &RecordBatch) -> Json {
    let schema = batch.schema();
    let rows = batch.num_rows();
    let mut columns = Vec::with_capacity(schema.fields().len());
    for (i, field) in schema.fields().iter().enumerate() {
        let col = batch.column(i);
        let nulls = col.null_count();
        let mut unique: BTreeSet<String> = BTreeSet::new();
        if rows > nulls {
            if let Ok(converter) = RowConverter::new(
                vec![SortField::new(col.data_type().clone())]
                    .into_iter()
                    .collect(),
            ) {
                if let Ok(encoded) = converter.convert_columns(&[col.clone()]) {
                    let mut seen = HashMap::new();
                    // Keep the first row of each distinct encoded value.
                    for (row, key) in encoded.iter().enumerate() {
                        if col.is_null(row) {
                            continue;
                        }
                        seen.entry(key.as_ref().to_vec()).or_insert(row);
                    }
                    let mut firsts: Vec<usize> = seen.into_values().collect();
                    firsts.sort_unstable();
                    for row in firsts {
                        if let Ok(v) = cell(col, row) {
                            unique.insert(show(&v, None, &TypeEnv::default(), false));
                        }
                    }
                }
            }
        }
        columns.push(serde_json::json!({
            "column": field.name(),
            "rows": rows,
            "nulls": nulls,
            "unique": unique.into_iter().collect::<Vec<String>>(),
        }));
    }
    Json::Array(columns)
}

/// Called by `std.frame.to_json` in native code. The interpreter writes the same pretty JSON.
fn frame_to_json(t: &TableVal, path: &str) -> Result<(), RuntimeError> {
    let json = fast_summary(t);
    let text = serde_json::to_string_pretty(&json)
        .map_err(|e| RuntimeError::new(format!("std.frame.to_json: {e}")))?;
    std::fs::write(path, text).map_err(|e| RuntimeError::new(format!("cannot write {path}: {e}")))
}

// ---- the ABI ---------------------------------------------------------------------------------

/// Copy the last error into `buf`; return the message length. Zero means no error.
///
/// # Safety: when `cap` is non-zero, `buf` must be valid for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_error(buf: *mut u8, cap: usize) -> usize {
    LAST_ERROR.with(|last| {
        let msg = last.borrow();
        let n = msg.len().saturating_sub(1); // the NUL is not part of the message
        if !buf.is_null() && cap > 0 {
            let take = n.min(cap - 1);
            // SAFETY: guaranteed by the caller.
            unsafe {
                std::ptr::copy_nonoverlapping(msg.as_ptr(), buf, take);
                *buf.add(take) = 0;
            }
        }
        n
    })
}

/// Call one `std.table` / `std.frame` operation.
///
/// `h` is the receiver handle (null for `read_csv`), `other` a second table handle for `concat`,
/// `args` a JSON array of scalars and arrays of scalars, `schemas` the schema declarations and
/// `result` the result schema name (or `#frame`/`#unit`). A null return means an error; the
/// message is available through [`tv_nt_error`].
///
/// # Safety: all pointers refer to data owned by generated code and valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_call(
    h: *const c_void,
    other: *const c_void,
    op: *const u8,
    op_len: usize,
    args: *const u8,
    args_len: usize,
    schemas: *const u8,
    schemas_len: usize,
    result: *const u8,
    result_len: usize,
) -> *mut c_void {
    let run = || -> Result<Value, RuntimeError> {
        let op = text(op, op_len);
        let result = text(result, result_len);
        let args_json: Json = serde_json::from_slice(bytes(args, args_len))
            .map_err(|e| RuntimeError::new(format!("invalid native table arguments: {e}")))?;
        let mut vals = match args_json {
            Json::Array(a) => a.iter().map(json_value).collect::<Result<Vec<_>, _>>()?,
            _ => return Err(RuntimeError::new("native table arguments must be a list")),
        };
        if op == "concat" {
            vals.insert(0, unsafe { borrow(h) }?);
            vals.insert(1, unsafe { borrow(other) }?);
        } else if !h.is_null() {
            vals.insert(0, unsafe { borrow(h) }?);
        }
        if op == "to_json" {
            let (Value::Frame(t) | Value::Table(t)) = &vals[0] else {
                return Err(RuntimeError::new("expected a Frame"));
            };
            let path = crate::table::want_str(&vals[1])?;
            frame_to_json(t, &path)?;
            return Ok(Value::Unit);
        }
        let path = format!("std::{op}");
        let schemas_text = text(schemas, schemas_len);
        let interp = interp_for(&schemas_text)?;
        crate::table::call(&interp, &path, &vals, &result_ty(&result, &schemas_text)?)
    };
    match run() {
        Ok(v) => into_handle(v),
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

/// The integer inside a handle, for scalar reductions such as `std.table.len`.
///
/// # Safety: `h` must be a live handle pointer returned by this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_i64(h: *const c_void) -> i64 {
    match unsafe { borrow(h) } {
        Ok(Value::Int(i)) => i,
        Ok(other) => {
            set_error(format!("expected an Int, found {}", other.type_name()));
            0
        }
        Err(e) => {
            set_error(e);
            0
        }
    }
}

/// Clone a handle. The clone shares the buffers and is dropped independently.
///
/// # Safety: `h` must be a live handle pointer returned by this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_clone(h: *const c_void) -> *mut c_void {
    match unsafe { borrow(h) } {
        Ok(Value::Frame(t)) => into_handle(Value::Frame(t)),
        Ok(Value::Table(t)) => into_handle(Value::Table(t)),
        Ok(other) => {
            set_error(format!("cannot clone {}", other.type_name()));
            std::ptr::null_mut()
        }
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Drop a handle. Safe to call twice on the same pointer.
///
/// # Safety: `h` must be a handle pointer returned by this module, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_drop(h: *mut c_void) {
    if !h.is_null() {
        // SAFETY: guaranteed by the caller.
        unsafe { drop(Box::from_raw(h as *mut Handle)) };
    }
}

/// Whether `frame_summary` (the interpreter) and the native fast path agree on a batch. Used by
/// the differential tests; generated code does not reference it.
#[doc(hidden)]
pub fn summary_matches(t: &TableVal) -> bool {
    frame_summary(t) == fast_summary(t)
}

/// Where Cargo wrote the static library that exports this module's symbols. `telvax build` links
/// it into AOT executables; the JIT resolves the same symbols from the process.
pub fn staticlib_path() -> Option<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut d = exe.parent();
        for _ in 0..6 {
            let Some(here) = d else { break };
            dirs.push(here.to_path_buf());
            d = here.parent();
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let root = std::path::Path::new(&manifest).join("../../target");
        for profile in ["debug", "release"] {
            dirs.push(root.join(profile));
        }
    }
    for dir in dirs {
        for candidate in [
            dir.join("libtelvax_runtime.a"),
            dir.join("deps/libtelvax_runtime.a"),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}
