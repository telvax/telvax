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
use std::io::Write;
use std::slice;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray, UInt32Array,
};
use arrow::compute::{cast, filter_record_batch, take};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use serde_json::Value as Json;
use telvax_hir::hir::{BinOp, Program, StructDef, UnOp};
use telvax_hir::{Prim, Ty};

use crate::show::{TypeEnv, show};
use crate::table::{build_column, cell, field_cell, frame_summary, schema_of};
use crate::value::{TableVal, Value};
use crate::{Interp, RuntimeError};

thread_local! {
    /// The last error of a table ABI call, as a NUL-terminated message.
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// One interpreter per schema text. The schema is a string constant in the lowered module, so
    /// every call of a program reuses the same key; rebuilding it was pure overhead.
    static INTERPS: RefCell<HashMap<(String, u8), Interp>> = RefCell::new(HashMap::new());
    /// Capabilities set explicitly by the host (the JIT CLI or a test), ahead of the env var.
    static CAPS: RefCell<Option<crate::Caps>> = const { RefCell::new(None) };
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

/// # Safety
///
/// `h` must be a live handle pointer returned by this module.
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

fn result_ty(name: &str, defs: &[StructDef]) -> Result<Ty, RuntimeError> {
    Ok(match name {
        "#frame" => Ty::Frame,
        "#unit" => Ty::Unit,
        "#int" => Ty::Prim(Prim::I64),
        "#float" => Ty::Prim(Prim::F64),
        "#int?" => Ty::Option(Box::new(Ty::Prim(Prim::I64))),
        "#float?" => Ty::Option(Box::new(Ty::Prim(Prim::F64))),
        other => {
            let i: usize = other
                .parse()
                .map_err(|_| RuntimeError::new(format!("invalid result `{other}`")))?;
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
    summarize(t.batch().unwrap_or_else(|e| panic!("{e}")))
}

/// The distinct non-null cells of `col`, as the exact text `frame_summary` would put in `unique`,
/// together with its null count. Kept shared by the JSON tree (used by the differential test) and
/// the streaming writer used by `to_json`.
fn distinct_texts(col: &arrow::array::ArrayRef, rows: usize) -> (usize, BTreeSet<String>) {
    use arrow::array::{
        BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeStringArray, StringArray, UInt8Array, UInt16Array,
        UInt32Array, UInt64Array,
    };
    use std::collections::HashSet;

    let nulls = col.null_count();
    let mut firsts: Vec<usize> = Vec::new();
    if rows > nulls {
        // Distinct cells are found with typed hash sets: no per-row `Value`, no Arrow row
        // encoding and no byte-vector allocation. Only the first row of each distinct value is
        // formatted afterwards through the interpreter's own `cell` + `show`, so the text is
        // byte-for-byte what `frame_summary` produces (f32 digits, RFC3339 dates, ...).
        macro_rules! distinct {
            ($array:ty) => {{
                let typed = col.as_any().downcast_ref::<$array>().expect("column dtype");
                let mut seen: HashSet<_> = HashSet::new();
                for (row, v) in typed.iter().enumerate() {
                    if let Some(v) = v {
                        if seen.insert(v) {
                            firsts.push(row);
                        }
                    }
                }
            }};
        }
        match col.data_type() {
            DataType::Int8 => distinct!(Int8Array),
            DataType::Int16 => distinct!(Int16Array),
            DataType::Int32 => distinct!(Int32Array),
            DataType::Int64 => distinct!(Int64Array),
            DataType::UInt8 => distinct!(UInt8Array),
            DataType::UInt16 => distinct!(UInt16Array),
            DataType::UInt32 => distinct!(UInt32Array),
            DataType::UInt64 => {
                let typed = col
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .expect("column dtype");
                let mut seen: HashSet<u64> = HashSet::new();
                for (row, v) in typed.iter().enumerate() {
                    if let Some(v) = v {
                        // `cell` rejects values above i64::MAX; `frame_summary` skipped them.
                        if i64::try_from(v).is_ok() && seen.insert(v) {
                            firsts.push(row);
                        }
                    }
                }
            }
            // f32/f64 do not implement Eq/Hash: deduplicate on their bit patterns. All NaN bit
            // patterns still print as `nan`, which the final BTreeSet collapses to one.
            DataType::Float32 => {
                let typed = col.as_any().downcast_ref::<Float32Array>().expect("dtype");
                let mut seen: HashSet<u32> = HashSet::new();
                for (row, v) in typed.iter().enumerate() {
                    if v.is_some_and(|v| seen.insert(v.to_bits())) {
                        firsts.push(row);
                    }
                }
            }
            DataType::Float64 => {
                let typed = col.as_any().downcast_ref::<Float64Array>().expect("dtype");
                let mut seen: HashSet<u64> = HashSet::new();
                for (row, v) in typed.iter().enumerate() {
                    if v.is_some_and(|v| seen.insert(v.to_bits())) {
                        firsts.push(row);
                    }
                }
            }
            DataType::Boolean => distinct!(BooleanArray),
            DataType::Utf8 => distinct!(StringArray),
            DataType::LargeUtf8 => distinct!(LargeStringArray),
            DataType::Date32 => distinct!(Date32Array),
            DataType::Date64 => distinct!(Date64Array),
            DataType::Timestamp(_, _) => {
                let mut seen: HashSet<i64> = HashSet::new();
                for row in 0..rows {
                    if !col.is_null(row) && seen.insert(timestamp_bits(col, row)) {
                        firsts.push(row);
                    }
                }
            }
            _ => {
                // Unsupported encodings take the exact, slower interpreter path.
                for row in 0..rows {
                    if !col.is_null(row) && cell(col, row).is_ok() {
                        firsts.push(row);
                    }
                }
            }
        }
    }
    let mut unique: BTreeSet<String> = BTreeSet::new();
    for row in firsts {
        // `cell` on a one-row slice is the same formatting path the interpreter uses.
        let one = col.slice(row, 1);
        if let Ok(v) = cell(&one, 0) {
            unique.insert(show(&v, None, &TypeEnv::default(), false));
        }
    }
    (nulls, unique)
}

pub(crate) fn summarize(batch: &RecordBatch) -> Json {
    let schema = batch.schema();
    let rows = batch.num_rows();
    let mut columns = Vec::with_capacity(schema.fields().len());
    for (i, field) in schema.fields().iter().enumerate() {
        let (nulls, unique) = distinct_texts(batch.column(i), rows);
        columns.push(serde_json::json!({
            "column": field.name(),
            "rows": rows,
            "nulls": nulls,
            "unique": unique.into_iter().collect::<Vec<String>>(),
        }));
    }
    Json::Array(columns)
}

/// The i64 instant of a timestamp cell, used only for distinct-value deduplication; the text we
/// emit still comes from `cell`, so formatting stays identical to the interpreter.
fn timestamp_bits(col: &arrow::array::ArrayRef, row: usize) -> i64 {
    use arrow::array::{
        TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray,
    };
    use arrow::datatypes::TimeUnit;
    let a = col.as_any();
    match col.data_type() {
        DataType::Timestamp(TimeUnit::Second, _) => a
            .downcast_ref::<TimestampSecondArray>()
            .expect("dtype")
            .value(row),
        DataType::Timestamp(TimeUnit::Millisecond, _) => a
            .downcast_ref::<TimestampMillisecondArray>()
            .expect("dtype")
            .value(row),
        DataType::Timestamp(TimeUnit::Microsecond, _) => a
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("dtype")
            .value(row),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => a
            .downcast_ref::<TimestampNanosecondArray>()
            .expect("dtype")
            .value(row),
        _ => unreachable!("timestamp column"),
    }
}

/// Write the same pretty JSON as `serde_json::to_string_pretty(&frame_summary(t))`, but stream it
/// to the file instead of building a `serde_json::Value` tree that holds every distinct cell.
/// Each string is still escaped by serde_json, so the bytes are identical to the interpreter's.
fn stream_summary<W: std::io::Write>(batch: &RecordBatch, w: &mut W) -> std::io::Result<()> {
    let schema = batch.schema();
    let rows = batch.num_rows();
    w.write_all(b"[\n")?;
    for (i, field) in schema.fields().iter().enumerate() {
        let (nulls, unique) = distinct_texts(batch.column(i), rows);
        w.write_all(b"  {\n    \"column\": ")?;
        serde_json::to_writer(&mut *w, field.name())?;
        write!(w, ",\n    \"rows\": {},\n    \"nulls\": {},", rows, nulls)?;
        if unique.is_empty() {
            w.write_all(b"\n    \"unique\": []")?;
        } else {
            w.write_all(b"\n    \"unique\": [\n")?;
            let last = unique.len() - 1;
            for (n, text) in unique.iter().enumerate() {
                w.write_all(b"      ")?;
                serde_json::to_writer(&mut *w, text)?;
                if n != last {
                    w.write_all(b",")?;
                }
                w.write_all(b"\n")?;
            }
            w.write_all(b"    ]")?;
        }
        w.write_all(b"\n  }")?;
        if i + 1 != schema.fields().len() {
            w.write_all(b",")?;
        }
        w.write_all(b"\n")?;
    }
    w.write_all(b"]")
}

/// Called by `std.frame.to_json` in native code. The interpreter writes the same pretty JSON.
pub(crate) fn frame_to_json(t: &TableVal, path: &str) -> Result<(), RuntimeError> {
    let file = std::fs::File::create(path)
        .map_err(|e| RuntimeError::new(format!("cannot write {path}: {e}")))?;
    let mut writer = std::io::BufWriter::with_capacity(1 << 20, file);
    stream_summary(t.batch()?, &mut writer)
        .map_err(|e| RuntimeError::new(format!("std.frame.to_json: {e}")))?;
    writer
        .flush()
        .map_err(|e| RuntimeError::new(format!("std.frame.to_json: {e}")))
}

/// Native fast path for `group_by` with a single text key column. The interpreter's generic path
/// encodes every key row into bytes with `RowConverter`; a typed hash map groups the same rows with
/// one hash each and no byte-vector allocation. Aggregation rules are copied from `table::group_by`
/// and the result passes through `conform`, so values and errors agree with the interpreter.
/// Composite and non-text keys keep the shared path.
fn native_group_by(
    t: &crate::value::TableVal,
    keys: &[String],
    aggs: &[String],
    result: &Ty,
    defs: &[StructDef],
) -> Result<Value, RuntimeError> {
    let Ty::Table(name) = result else {
        return Err(RuntimeError::new(
            "`group_by` needs a statically known row type",
        ));
    };
    let fields = defs
        .iter()
        .find(|d| d.name == *name)
        .map(|d| d.fields.as_slice())
        .ok_or_else(|| RuntimeError::new(format!("unknown type `{name}`")))?;
    let batch = t.batch()?;
    let key_name = keys
        .first()
        .ok_or_else(|| RuntimeError::new("`group_by` needs a key column"))?;
    let key_index = batch
        .schema()
        .index_of(key_name)
        .map_err(|_| RuntimeError::new(format!("no column `{key_name}` to group by")))?;
    if keys.len() != 1
        || !matches!(
            batch.column(key_index).data_type(),
            DataType::Utf8 | DataType::LargeUtf8
        )
    {
        return shared_group_by(t, keys, aggs, result, defs);
    }
    let key = batch.column(key_index).clone();
    let rows = batch.num_rows();
    #[derive(PartialEq, Eq, Hash)]
    enum GroupKey {
        Null,
        Text(String),
    }
    let typed = key
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("UTF-8 key column");
    let mut seen: HashMap<GroupKey, usize> = HashMap::new();
    let mut firsts: Vec<u32> = Vec::new();
    let mut group_of: Vec<usize> = Vec::with_capacity(rows);
    for i in 0..rows {
        let k = if key.is_null(i) {
            GroupKey::Null
        } else {
            GroupKey::Text(typed.value(i).to_string())
        };
        let g = *seen.entry(k).or_insert_with(|| {
            firsts.push(i as u32);
            firsts.len() - 1
        });
        group_of.push(g);
    }
    let groups = firsts.len();
    let mut out: Vec<(String, ArrayRef)> = Vec::new();
    let first = UInt32Array::from(firsts);
    out.push((
        key_name.clone(),
        take(&key, &first, None).map_err(|e| RuntimeError::new(format!("grouping: {e}")))?,
    ));

    for spec in aggs {
        let Some((column, func)) = spec.split_once(':') else {
            return Err(RuntimeError::new(format!(
                "write the aggregation as `column:function`, found `{spec}`"
            )));
        };
        let ci = batch
            .schema()
            .index_of(column)
            .map_err(|_| RuntimeError::new(format!("no column `{column}` to aggregate")))?;
        let col = batch.column(ci).clone();
        let array: ArrayRef = match func {
            "count" => {
                let mut n = vec![0i64; groups];
                for g in &group_of {
                    n[*g] += 1;
                }
                Arc::new(Int64Array::from(n))
            }
            "sum" | "mean" | "min" | "max" => {
                let float = func == "mean"
                    || matches!(col.data_type(), DataType::Float32 | DataType::Float64);
                if float {
                    let v = cast(&col, &DataType::Float64)
                        .map_err(|e| RuntimeError::new(format!("grouping: {e}")))?;
                    let v = v.as_any().downcast_ref::<Float64Array>().expect("dtype");
                    let mut vals: Vec<Vec<f64>> = vec![Vec::new(); groups];
                    let mut n = vec![0u64; groups];
                    for (g, x) in group_of.iter().zip(v.iter()) {
                        let Some(x) = x else { continue };
                        n[*g] += 1;
                        vals[*g].push(x);
                    }
                    let values = vals.iter().zip(&n).map(|(v, n)| {
                        if v.is_empty() {
                            None
                        } else if func == "min" {
                            Some(v.iter().copied().fold(f64::INFINITY, f64::min))
                        } else if func == "max" {
                            Some(v.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                        } else {
                            let total = crate::accum::pairwise_sum(v);
                            Some(if func == "mean" {
                                total / *n as f64
                            } else {
                                total
                            })
                        }
                    });
                    Arc::new(Float64Array::from_iter(values))
                } else {
                    let v = cast(&col, &DataType::Int64)
                        .map_err(|e| RuntimeError::new(format!("grouping: {e}")))?;
                    let v = v.as_any().downcast_ref::<Int64Array>().expect("dtype");
                    let mut acc: Vec<Option<i64>> = vec![None; groups];
                    for (g, x) in group_of.iter().zip(v.iter()) {
                        let Some(x) = x else { continue };
                        acc[*g] = Some(match (acc[*g], func) {
                            (None, _) => x,
                            (Some(a), "min") => a.min(x),
                            (Some(a), "max") => a.max(x),
                            (Some(a), _) => a.checked_add(x).ok_or_else(|| {
                                RuntimeError::new(format!(
                                    "the sum of `{column}` does not fit in an Int"
                                ))
                            })?,
                        });
                    }
                    Arc::new(Int64Array::from(acc))
                }
            }
            other => return Err(RuntimeError::new(format!("unknown aggregation `{other}`"))),
        };
        out.push((format!("{column}_{func}"), array));
    }
    let built =
        RecordBatch::try_from_iter(out).map_err(|e| RuntimeError::new(format!("grouping: {e}")))?;
    let conformed = crate::table::conform(&built, fields)?;
    Ok(Value::Table(Arc::new(crate::value::TableVal::new(
        name.clone(),
        conformed,
    ))))
}

/// Composite and non-text keys take the interpreter's shared `group_by` implementation.
fn shared_group_by(
    t: &crate::value::TableVal,
    keys: &[String],
    aggs: &[String],
    result: &Ty,
    defs: &[StructDef],
) -> Result<Value, RuntimeError> {
    let interp = crate::Interp::new(Program {
        imports: Vec::new(),
        import_spans: Vec::new(),
        structs: defs.to_vec(),
        enums: Vec::new(),
        globals: Vec::new(),
        fns: Vec::new(),
        serve: Vec::new(),
        on_start: Vec::new(),
        on_error: Vec::new(),
        middleware: Vec::new(),
        serve_env: Vec::new(),
    })?;
    crate::table::call(
        &interp,
        "std::group_by",
        &[
            Value::Table(Arc::new(t.clone())),
            Value::vec(keys.iter().map(|k| Value::str(k.clone())).collect()),
            Value::vec(aggs.iter().map(|a| Value::str(a.clone())).collect()),
        ],
        result,
    )
}

// ---- closures --------------------------------------------------------------------------------

/// A closure body lowered by the compiler. The grammar is deliberately small: field accesses on
/// the row parameter, literals, comparison / arithmetic / logical operators, unary operators and
/// `if`. Anything else is diagnosed at compile time with its source span.
enum CExpr {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Field(String),
    Bin(BinOp, Box<CExpr>, Box<CExpr>),
    Un(UnOp, Box<CExpr>),
    If(Box<CExpr>, Box<CExpr>, Option<Box<CExpr>>),
    Some(Box<CExpr>),
    None,
}

fn bin_op(name: &str) -> Option<BinOp> {
    Some(match name {
        "Or" => BinOp::Or,
        "And" => BinOp::And,
        "Eq" => BinOp::Eq,
        "NotEq" => BinOp::NotEq,
        "Lt" => BinOp::Lt,
        "LtEq" => BinOp::LtEq,
        "Gt" => BinOp::Gt,
        "GtEq" => BinOp::GtEq,
        "Add" => BinOp::Add,
        "Sub" => BinOp::Sub,
        "Mul" => BinOp::Mul,
        "Div" => BinOp::Div,
        "Rem" => BinOp::Rem,
        "BitAnd" => BinOp::BitAnd,
        "BitOr" => BinOp::BitOr,
        "BitXor" => BinOp::BitXor,
        "Shl" => BinOp::Shl,
        "Shr" => BinOp::Shr,
        _ => return None,
    })
}

fn un_op(name: &str) -> Option<UnOp> {
    Some(match name {
        "Neg" => UnOp::Neg,
        "Not" => UnOp::Not,
        "BitNot" => UnOp::BitNot,
        _ => return None,
    })
}

fn parse_cexpr(j: &Json) -> Result<CExpr, RuntimeError> {
    let bad = || RuntimeError::new("invalid native closure body");
    Ok(match j["k"].as_str().ok_or_else(bad)? {
        "i" => CExpr::Int(j["v"].as_i64().ok_or_else(bad)?),
        "f" => CExpr::Float(j["v"].as_f64().ok_or_else(bad)?),
        "s" => CExpr::Str(j["v"].as_str().ok_or_else(bad)?.to_string()),
        "b" => CExpr::Bool(j["v"].as_bool().ok_or_else(bad)?),
        "c" => CExpr::Field(j["n"].as_str().ok_or_else(bad)?.to_string()),
        "o" => CExpr::Bin(
            bin_op(j["op"].as_str().ok_or_else(bad)?).ok_or_else(bad)?,
            Box::new(parse_cexpr(&j["l"])?),
            Box::new(parse_cexpr(&j["r"])?),
        ),
        "u" => CExpr::Un(
            un_op(j["op"].as_str().ok_or_else(bad)?).ok_or_else(bad)?,
            Box::new(parse_cexpr(&j["e"])?),
        ),
        "some" => CExpr::Some(Box::new(parse_cexpr(&j["e"])?)),
        "none" => CExpr::None,
        "if" => CExpr::If(
            Box::new(parse_cexpr(&j["c"])?),
            Box::new(parse_cexpr(&j["t"])?),
            if j["e"].is_null() {
                None
            } else {
                Some(Box::new(parse_cexpr(&j["e"])?))
            },
        ),
        _ => return Err(bad()),
    })
}

/// The compiler puts closures into the argument list as a marked JSON string.
fn closure_arg(v: &Value) -> Result<CExpr, RuntimeError> {
    let Value::Str(s) = v else {
        return Err(RuntimeError::new("expected a closure argument"));
    };
    let text = s
        .strip_prefix("@tv_closure:")
        .ok_or_else(|| RuntimeError::new("invalid native closure argument"))?;
    let json: Json = serde_json::from_str(text)
        .map_err(|e| RuntimeError::new(format!("invalid native closure body: {e}")))?;
    parse_cexpr(&json)
}

fn eval_cexpr(e: &CExpr, t: &TableVal, row: usize) -> Result<Value, RuntimeError> {
    Ok(match e {
        CExpr::Int(i) => Value::Int(*i),
        CExpr::Float(x) => Value::Float(*x),
        CExpr::Str(s) => Value::str(s.clone()),
        CExpr::Bool(b) => Value::Bool(*b),
        CExpr::Field(name) => {
            let schema = t.batch()?.schema();
            let field = schema
                .field_with_name(name)
                .map_err(|_| RuntimeError::new(format!("the table has no column `{name}`")))?;
            let i = schema.index_of(name).expect("field by name");
            field_cell(field, t.batch()?.column(i), row)?
        }
        CExpr::Un(op, inner) => {
            let v = eval_cexpr(inner, t, row)?;
            match (op, &v) {
                (UnOp::Neg, Value::Int(i)) => i
                    .checked_neg()
                    .map(Value::Int)
                    .ok_or_else(|| RuntimeError::new("integer overflow"))?,
                (UnOp::Neg, Value::Float(x)) => Value::Float(-x),
                (UnOp::BitNot, Value::Int(i)) => Value::Int(!i),
                (UnOp::Not, Value::Bool(b)) => Value::Bool(!b),
                (op, v) => {
                    return Err(RuntimeError::new(format!(
                        "cannot apply {op:?} to {}",
                        v.type_name()
                    )));
                }
            }
        }
        CExpr::If(cond, yes, no) => {
            let Value::Bool(ok) = eval_cexpr(cond, t, row)? else {
                return Err(RuntimeError::new("an `if` condition must be Bool"));
            };
            if ok {
                eval_cexpr(yes, t, row)?
            } else if let Some(no) = no {
                eval_cexpr(no, t, row)?
            } else {
                Value::Unit
            }
        }
        CExpr::Some(inner) => Value::some(eval_cexpr(inner, t, row)?),
        CExpr::None => Value::none(),
        CExpr::Bin(op, l, r) => {
            // Short circuit `&&` / `||` exactly as the interpreter does.
            let lv = eval_cexpr(l, t, row)?;
            match (op, &lv) {
                (BinOp::And, Value::Bool(false)) => Value::Bool(false),
                (BinOp::Or, Value::Bool(true)) => Value::Bool(true),
                _ => crate::interp::native_binary(*op, lv, eval_cexpr(r, t, row)?)?,
            }
        }
    })
}

/// Native `filter`: one row predicate evaluation per row, then one Arrow filtering kernel.
fn native_filter(t: &TableVal, ast: &CExpr) -> Result<Value, RuntimeError> {
    let mut keep = Vec::with_capacity(t.rows());
    for row in 0..t.rows() {
        match eval_cexpr(ast, t, row)? {
            Value::Bool(b) => keep.push(b),
            other => {
                return Err(RuntimeError::new(format!(
                    "filter predicate returned {}",
                    other.type_name()
                )));
            }
        }
    }
    let mask = BooleanArray::from(keep);
    let batch = filter_record_batch(t.batch()?, &mask)
        .map_err(|e| RuntimeError::new(format!("filtering: {e}")))?;
    Ok(Value::Table(Arc::new(TableVal::new(
        t.schema.clone(),
        batch,
    ))))
}

/// Native `with_column`: the same per-row closure evaluation, then the interpreter's column
/// builder and schema checks so values, nulls and errors agree with `telvax run`.
fn native_with_column(
    t: &TableVal,
    name: &str,
    ast: &CExpr,
    result: &Ty,
    defs: &[StructDef],
) -> Result<Value, RuntimeError> {
    let Ty::Table(schema_name) = result else {
        return Err(RuntimeError::new(
            "`with_column` needs a statically known row type",
        ));
    };
    let fields = defs
        .iter()
        .find(|d| d.name == *schema_name)
        .map(|d| d.fields.as_slice())
        .ok_or_else(|| RuntimeError::new(format!("unknown type `{schema_name}`")))?;
    let Some((_, ty)) = fields.iter().find(|(n, _)| n == name) else {
        return Err(RuntimeError::new(format!(
            "`with_column` has no column `{name}` in its result"
        )));
    };
    let mut cells = Vec::with_capacity(t.rows());
    for row in 0..t.rows() {
        cells.push(eval_cexpr(ast, t, row)?);
    }
    let added = build_column(ty, &cells)?;
    let current = t.batch()?.schema();
    let mut columns = Vec::with_capacity(fields.len());
    for (field, _) in fields {
        if field == name {
            columns.push(added.clone());
        } else {
            let i = current
                .index_of(field)
                .map_err(|_| RuntimeError::new(format!("the table has no column `{field}`")))?;
            columns.push(t.batch()?.column(i).clone());
        }
    }
    let batch = RecordBatch::try_new(schema_of(fields)?, columns)
        .map_err(|e| RuntimeError::new(format!("adding the column: {e}")))?;
    Ok(Value::Table(Arc::new(TableVal::new(
        schema_name.clone(),
        batch,
    ))))
}

// ---- capabilities -----------------------------------------------------------------------------

/// The native path uses the same `fs.read` / `fs.write` rules as `telvax run`. The CLI sets
/// `TELVAX_NATIVE_CAPS` from `--allow` for the JIT; an AOT executable reads it at run time.
fn native_caps() -> Result<crate::Caps, RuntimeError> {
    if let Some(caps) = CAPS.with(|c| *c.borrow()) {
        return Ok(caps);
    }
    match std::env::var("TELVAX_NATIVE_CAPS") {
        Ok(list) => crate::Caps::parse(&list).map_err(RuntimeError::new),
        Err(_) => Ok(crate::Caps::ALL),
    }
}

/// Set this thread's capabilities from the `--allow` list. Generated AOT code can call this at
/// start-up; the JIT CLI calls it before invoking a function.
///
/// # Safety
///
/// `p` must point to `n` readable bytes for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_set_caps(p: *const u8, n: usize) {
    let list = String::from_utf8_lossy(bytes(p, n));
    let caps = crate::Caps::parse(&list).unwrap_or(crate::Caps::ALL);
    CAPS.with(|c| *c.borrow_mut() = Some(caps));
}

fn make_interp(defs: &[StructDef], caps: crate::Caps) -> Result<Interp, RuntimeError> {
    let program = Program {
        imports: Vec::new(),
        import_spans: Vec::new(),
        structs: defs.to_vec(),
        enums: Vec::new(),
        globals: Vec::new(),
        fns: Vec::new(),
        serve: Vec::new(),
        on_start: Vec::new(),
        on_error: Vec::new(),
        middleware: Vec::new(),
        serve_env: Vec::new(),
    };
    Interp::with_caps(program, false, caps)
}

/// Enforce the same capability rule the interpreter applies to a std function, with the exact
/// same error message.
fn require_cap(
    path: &str,
    schemas_text: &str,
    defs: &[StructDef],
    caps: crate::Caps,
) -> Result<(), RuntimeError> {
    let key = (schemas_text.to_string(), caps.bits());
    let mut found = None;
    INTERPS.with(|map| {
        let mut map = map.borrow_mut();
        let interp = match map.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => match make_interp(defs, caps) {
                Ok(i) => e.insert(i),
                Err(err) => {
                    found = Some(Err(err));
                    return;
                }
            },
        };
        found = Some(interp.require(path));
    });
    found.unwrap_or(Ok(()))
}

// ---- the ABI ---------------------------------------------------------------------------------

/// Copy the last error into `buf`; return the message length. Zero means no error.
///
/// # Safety
///
/// When `cap` is non-zero, `buf` must be valid for `cap` bytes.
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
/// # Safety
///
/// All pointers refer to data owned by generated code and valid for the call.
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
        let schemas_text = text(schemas, schemas_len);
        let defs = parse_schemas(&schemas_text)?;
        let ty = result_ty(&result, &defs)?;
        let caps = native_caps()?;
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
            require_cap("std::frame::to_json", &schemas_text, &defs, caps)?;
            frame_to_json(t, &path)?;
            return Ok(Value::Unit);
        }
        if op == "filter" {
            let Value::Table(t) = &vals[0] else {
                return Err(RuntimeError::new("expected a Table"));
            };
            return native_filter(t, &closure_arg(&vals[1])?);
        }
        if op == "with_column" {
            let Value::Table(t) = &vals[0] else {
                return Err(RuntimeError::new("expected a Table"));
            };
            let name = crate::table::want_str(&vals[1])?;
            let ast = closure_arg(&vals[2])?;
            return native_with_column(t, &name, &ast, &ty, &defs);
        }
        if op == "group_by" {
            let Value::Table(t) = &vals[0] else {
                return Err(RuntimeError::new("expected a Table"));
            };
            let keys = crate::table::want_names(&vals[1])?;
            let aggs = crate::table::want_names(&vals[2])?;
            return native_group_by(t, &keys, &aggs, &ty, &defs);
        }
        let path = format!("std::table::{op}");
        require_cap(&path, &schemas_text, &defs, caps)?;
        let mut outcome = Ok(Value::Unit);
        INTERPS.with(|map| {
            let mut map = map.borrow_mut();
            let interp = match map.entry((schemas_text, caps.bits())) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => match make_interp(&defs, caps) {
                    Ok(i) => e.insert(i),
                    Err(err) => {
                        outcome = Err(err);
                        return;
                    }
                },
            };
            outcome = crate::table::call(interp, &path, &vals, &ty);
        });
        outcome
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
/// # Safety
///
/// `h` must be a live handle pointer returned by this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_i64(h: *const c_void) -> i64 {
    match unsafe { borrow(h) } {
        Ok(Value::Enum(e)) if e.name == "Option" => match e.fields.first() {
            Some(Value::Int(i)) => *i,
            _ => 0,
        },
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

/// The floating-point result inside a handle, for reductions such as `std.table.mean`.
///
/// # Safety
///
/// `h` must be a live handle pointer returned by this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_f64(h: *const c_void) -> f64 {
    match unsafe { borrow(h) } {
        Ok(Value::Enum(e)) if e.name == "Option" => match e.fields.first() {
            Some(Value::Float(x)) => *x,
            Some(Value::Int(i)) => *i as f64,
            _ => f64::NAN,
        },
        Ok(Value::Float(x)) => x,
        Ok(Value::Int(i)) => i as f64,
        Ok(other) => {
            set_error(format!("expected a Float, found {}", other.type_name()));
            f64::NAN
        }
        Err(e) => {
            set_error(e);
            f64::NAN
        }
    }
}

/// Whether the handle holds a null scalar (`None`), for nullable reductions.
///
/// # Safety
///
/// `h` must be a live handle pointer returned by this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_nt_is_null(h: *const c_void) -> i32 {
    match unsafe { borrow(h) } {
        Ok(Value::Enum(e)) if e.name == "Option" && e.variant == "None" => 1,
        Ok(_) => 0,
        Err(e) => {
            set_error(e);
            0
        }
    }
}

/// Clone a handle. The clone shares the buffers and is dropped independently.
///
/// # Safety
///
/// `h` must be a live handle pointer returned by this module.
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
/// # Safety
///
/// `h` must be a handle pointer returned by this module, or null.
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
