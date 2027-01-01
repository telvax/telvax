//! Arrow-backed tables (`Table<Row>`) and the `std.table` functions.
//!
//! A table is one Arrow `RecordBatch` whose columns follow the fields of a struct. Numeric
//! columns are exposed as tensors that share the batch's buffers, so reading a column copies
//! nothing. CSV and Parquet files are decoded straight into Arrow arrays.

use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringArray, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array, make_array,
};
use arrow::buffer::NullBuffer;
use arrow::compute::{
    SortColumn, SortOptions, cast, concat, concat_batches, filter_record_batch, lexsort_to_indices,
    take, take_record_batch,
};
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, Field, Schema, TimeUnit, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};
use arrow::temporal_conversions::{as_date, as_datetime};
use chrono::{Datelike, TimeZone};
use serde_json::Value as Json;
use telvax_hir::table_ops::{JoinKind, Side};
use telvax_hir::{Prim, Ty};

use crate::interp::{Interp, RuntimeError};
use crate::value::{
    LazySource, LazyTableVal, LazyTransform, StructVal, TableVal, TensorVal, Value,
};

type Res = Result<Value, RuntimeError>;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn io<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> RuntimeError + '_ {
    move |e| RuntimeError::new(format!("{what}: {e}"))
}

pub(crate) fn arrow_type(ty: &Ty) -> Result<DataType, RuntimeError> {
    Ok(match ty {
        Ty::Option(inner) if !matches!(**inner, Ty::Option(_)) => return arrow_type(inner),
        Ty::Prim(Prim::I8) => DataType::Int8,
        Ty::Prim(Prim::I16) => DataType::Int16,
        Ty::Prim(Prim::I32) => DataType::Int32,
        Ty::Prim(Prim::I64) => DataType::Int64,
        Ty::Prim(Prim::U8) => DataType::UInt8,
        Ty::Prim(Prim::U16) => DataType::UInt16,
        Ty::Prim(Prim::U32) => DataType::UInt32,
        Ty::Prim(Prim::U64) => DataType::UInt64,
        Ty::Prim(Prim::F32) => DataType::Float32,
        Ty::Prim(Prim::F64) => DataType::Float64,
        Ty::Prim(Prim::Bool) => DataType::Boolean,
        Ty::Prim(Prim::Str) => DataType::Utf8,
        Ty::Prim(Prim::Date) => DataType::Date32,
        Ty::Prim(Prim::Timestamp) => DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        Ty::Vec(elem) => DataType::List(Arc::new(Field::new(
            "item",
            arrow_type(elem)?,
            matches!(**elem, Ty::Option(_)),
        ))),
        other => return err(format!("`{other}` cannot be a table column")),
    })
}

pub(crate) fn schema_of(fields: &[(String, Ty)]) -> Result<Arc<Schema>, RuntimeError> {
    let cols = fields
        .iter()
        .map(|(n, t)| Ok(Field::new(n, arrow_type(t)?, matches!(t, Ty::Option(_)))))
        .collect::<Result<Vec<_>, RuntimeError>>()?;
    Ok(Arc::new(Schema::new(cols)))
}

/// One cell as a runtime value.
pub(crate) fn cell(array: &ArrayRef, i: usize) -> Result<Value, RuntimeError> {
    macro_rules! int {
        ($t:ty) => {
            Value::Int(i64::from(
                array.as_any().downcast_ref::<$t>().expect("dtype").value(i),
            ))
        };
    }
    Ok(match array.data_type() {
        DataType::Int8 => int!(Int8Array),
        DataType::Int16 => int!(Int16Array),
        DataType::Int32 => int!(Int32Array),
        DataType::Int64 => int!(Int64Array),
        DataType::UInt8 => int!(UInt8Array),
        DataType::UInt16 => int!(UInt16Array),
        DataType::UInt32 => int!(UInt32Array),
        DataType::UInt64 => {
            let v = array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("dtype")
                .value(i);
            Value::Int(
                i64::try_from(v)
                    .map_err(|_| RuntimeError::new("u64 value does not fit in an i64"))?,
            )
        }
        DataType::Float32 => Value::Float(f64::from(
            array
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("dtype")
                .value(i),
        )),
        DataType::Float64 => Value::Float(
            array
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("dtype")
                .value(i),
        ),
        DataType::Boolean => Value::Bool(
            array
                .as_any()
                .downcast_ref::<BooleanArray>()
                .expect("dtype")
                .value(i),
        ),
        DataType::Utf8 => Value::str(
            array
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("dtype")
                .value(i),
        ),
        DataType::LargeUtf8 => Value::str(
            array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("dtype")
                .value(i),
        ),
        DataType::Date32 => Value::str(format_date(as_date::<Date32Type>(i64::from(
            array
                .as_any()
                .downcast_ref::<Date32Array>()
                .expect("dtype")
                .value(i),
        )))?),
        DataType::Date64 => Value::str(format_date(as_date::<Date64Type>(
            array
                .as_any()
                .downcast_ref::<Date64Array>()
                .expect("dtype")
                .value(i),
        ))?),
        DataType::Timestamp(unit, _) => {
            macro_rules! ts {
                ($t:ty, $a:ty) => {
                    as_datetime::<$t>(array.as_any().downcast_ref::<$a>().expect("dtype").value(i))
                };
            }
            let naive = match unit {
                TimeUnit::Second => ts!(TimestampSecondType, TimestampSecondArray),
                TimeUnit::Millisecond => ts!(TimestampMillisecondType, TimestampMillisecondArray),
                TimeUnit::Microsecond => ts!(TimestampMicrosecondType, TimestampMicrosecondArray),
                TimeUnit::Nanosecond => ts!(TimestampNanosecondType, TimestampNanosecondArray),
            };
            let naive = naive.ok_or_else(|| RuntimeError::new("timestamp out of range"))?;
            Value::str(
                chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(naive, chrono::Utc)
                    .to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true),
            )
        }
        DataType::List(_) => {
            use arrow::array::ListArray;
            let list = array.as_any().downcast_ref::<ListArray>().expect("dtype");
            if list.is_null(i) {
                Value::none()
            } else {
                let items = list.value(i);
                let mut out = Vec::with_capacity(items.len());
                for k in 0..items.len() {
                    out.push(cell(&items, k)?);
                }
                Value::vec(out)
            }
        }
        DataType::LargeList(_) => {
            use arrow::array::LargeListArray;
            let list = array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .expect("dtype");
            if list.is_null(i) {
                Value::none()
            } else {
                let items = list.value(i);
                let mut out = Vec::with_capacity(items.len());
                for k in 0..items.len() {
                    out.push(cell(&items, k)?);
                }
                Value::vec(out)
            }
        }
        other => return err(format!("unsupported column type {other}")),
    })
}

fn format_date(d: Option<chrono::NaiveDate>) -> Result<String, RuntimeError> {
    d.map(|d| d.format("%Y-%m-%d").to_string())
        .ok_or_else(|| RuntimeError::new("date out of range"))
}

/// `"2026-10-17"` as days since 1970-01-01.
pub(crate) fn parse_date(s: &str) -> Result<i32, RuntimeError> {
    let d = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
        .map_err(|_| RuntimeError::new(format!("`{s}` is not a Date; write it as YYYY-MM-DD")))?;
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch");
    i32::try_from(d.signed_duration_since(epoch).num_days())
        .map_err(|_| RuntimeError::new(format!("`{s}` is out of range for a Date")))
}

/// `"2026-10-17T16:53:03Z"` (any offset, or none meaning UTC) as microseconds since the epoch.
pub(crate) fn parse_timestamp(s: &str) -> Result<i64, RuntimeError> {
    let bad = || {
        RuntimeError::new(format!(
            "`{s}` is not a Timestamp; write it as YYYY-MM-DDTHH:MM:SSZ"
        ))
    };
    let utc = match chrono::DateTime::parse_from_rfc3339(s) {
        Ok(t) => t.naive_utc(),
        Err(_) => chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f")
            .or_else(|_| chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S%.f"))
            .map_err(|_| bad())?,
    };
    Ok(utc.and_utc().timestamp_micros())
}

/// A cell of a column declared `T?`: `Some(value)`, or `None` for a null.
pub(crate) fn field_cell(field: &Field, col: &ArrayRef, i: usize) -> Result<Value, RuntimeError> {
    if !field.is_nullable() {
        return cell(col, i);
    }
    if col.is_null(i) {
        return Ok(Value::none());
    }
    cell(col, i).map(Value::some)
}

/// A pandas-like profile of a table: one object per column, in file order, with its name, row
/// count, number of nulls and the distinct non-null values as text, sorted. `Value::to_string`
/// writes numbers the way Python writes them, which is what pandas' `str(v)` gives.
pub(crate) fn frame_summary(t: &TableVal) -> Json {
    crate::native_table::summarize(t.batch().expect("valid table"))
}

impl TableVal {
    pub fn rows(&self) -> usize {
        self.batch().map(|b| b.num_rows()).unwrap_or(0)
    }

    /// Row `i` as a struct value.
    pub fn row(&self, i: usize) -> Result<Value, RuntimeError> {
        if i >= self.rows() {
            return err(format!(
                "index out of bounds: the length is {} but the index is {i}",
                self.rows()
            ));
        }
        let schema = self.batch()?.schema();
        let mut fields = Vec::with_capacity(schema.fields().len());
        for (f, col) in schema.fields().iter().zip(self.batch()?.columns()) {
            fields.push((f.name().clone(), field_cell(f, col, i)?));
        }
        Ok(Value::Struct(Arc::new(StructVal {
            name: self.schema.clone(),
            fields,
        })))
    }

    /// A column: numeric columns become zero-copy tensors, the others plain vectors.
    pub fn column(&self, name: &str) -> Result<Value, RuntimeError> {
        // For CSV tables, resolve field metadata from the declared fields without
        // materializing the whole batch: only the requested column is decoded.
        let (idx, field) =
            match &self.csv_source {
                Some((_, fields)) => {
                    let idx = fields.iter().position(|(n, _)| n == name).ok_or_else(|| {
                        RuntimeError::new(format!("table has no column `{name}`"))
                    })?;
                    let dt = arrow_type(&fields[idx].1)?;
                    let nullable = matches!(fields[idx].1, Ty::Option(_));
                    (idx, Field::new(name, dt, nullable))
                }
                None => {
                    let idx =
                        self.batch()?.schema().index_of(name).map_err(|_| {
                            RuntimeError::new(format!("table has no column `{name}`"))
                        })?;
                    (idx, self.batch()?.schema().field(idx).clone())
                }
            };
        let col = match self.csv_column(field.name()) {
            Some(res) => res?,
            None => self.batch()?.column(idx).clone(),
        };
        if field.is_nullable() {
            return Ok(Value::vec(
                (0..col.len())
                    .map(|i| field_cell(&field, &col, i))
                    .collect::<Result<_, _>>()?,
            ));
        }
        if col.data_type().is_numeric() {
            return Ok(Value::Tensor(Arc::new(TensorVal::from_array(
                vec![col.len()],
                col,
            )?)));
        }
        Ok(Value::vec(
            (0..col.len())
                .map(|i| cell(&col, i))
                .collect::<Result<_, _>>()?,
        ))
    }

    pub fn to_json(&self) -> Json {
        let batch = self.batch().expect("valid table");
        let schema = batch.schema();
        Json::Array(
            (0..batch.num_rows())
                .map(|i| {
                    let mut m = serde_json::Map::new();
                    for (f, col) in schema.fields().iter().zip(batch.columns()) {
                        m.insert(
                            f.name().clone(),
                            field_cell(f, col, i)
                                .map(|v| v.to_json())
                                .unwrap_or(Json::Null),
                        );
                    }
                    Json::Object(m)
                })
                .collect(),
        )
    }
}

/// Builds a batch whose columns follow `fields` from struct values.
pub(crate) fn rows_to_batch(
    fields: &[(String, Ty)],
    rows: &[Value],
) -> Result<RecordBatch, RuntimeError> {
    let schema = schema_of(fields)?;
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(fields.len());
    for (name, ty) in fields {
        let mut cells = Vec::with_capacity(rows.len());
        for r in rows {
            let Value::Struct(s) = r else {
                return err("a table is built from structs");
            };
            let v = s
                .fields
                .iter()
                .find(|(n, _)| n.as_str() == name)
                .map(|(_, v)| v)
                .ok_or_else(|| RuntimeError::new(format!("row has no field `{name}`")))?;
            cells.push(v.clone());
        }
        columns.push(build_column(ty, &cells)?);
    }
    RecordBatch::try_new(schema, columns).map_err(io("building the table"))
}

pub(crate) fn build_column(ty: &Ty, cells: &[Value]) -> Result<ArrayRef, RuntimeError> {
    if let Ty::Option(inner) = ty {
        return build_nullable(inner, cells);
    }
    let int = |v: &Value| match v {
        Value::Int(i) => Ok(*i),
        other => err(format!("expected an integer, found {}", other.type_name())),
    };
    let float = |v: &Value| match v {
        Value::Float(x) => Ok(*x),
        Value::Int(i) => Ok(*i as f64),
        other => err(format!("expected a number, found {}", other.type_name())),
    };
    macro_rules! ints {
        ($arr:ident, $t:ty) => {{
            let mut out: Vec<$t> = Vec::with_capacity(cells.len());
            for c in cells {
                out.push(
                    <$t>::try_from(int(c)?)
                        .map_err(|_| RuntimeError::new("integer out of range for the column"))?,
                );
            }
            Arc::new($arr::from(out)) as ArrayRef
        }};
    }
    Ok(match ty {
        Ty::Prim(Prim::I8) => ints!(Int8Array, i8),
        Ty::Prim(Prim::I16) => ints!(Int16Array, i16),
        Ty::Prim(Prim::I32) => ints!(Int32Array, i32),
        Ty::Prim(Prim::I64) => ints!(Int64Array, i64),
        Ty::Prim(Prim::U8) => ints!(UInt8Array, u8),
        Ty::Prim(Prim::U16) => ints!(UInt16Array, u16),
        Ty::Prim(Prim::U32) => ints!(UInt32Array, u32),
        Ty::Prim(Prim::U64) => ints!(UInt64Array, u64),
        Ty::Prim(Prim::F32) => Arc::new(Float32Array::from(
            cells
                .iter()
                .map(|c| float(c).map(|x| x as f32))
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Ty::Prim(Prim::F64) => Arc::new(Float64Array::from(
            cells.iter().map(float).collect::<Result<Vec<_>, _>>()?,
        )),
        Ty::Prim(Prim::Bool) => Arc::new(BooleanArray::from(
            cells
                .iter()
                .map(|c| match c {
                    Value::Bool(b) => Ok(*b),
                    other => err(format!("expected a bool, found {}", other.type_name())),
                })
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Ty::Prim(Prim::Date) => Arc::new(Date32Array::from(
            text_cells(cells)?
                .iter()
                .map(|s| parse_date(s))
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Ty::Prim(Prim::Timestamp) => Arc::new(
            TimestampMicrosecondArray::from(
                text_cells(cells)?
                    .iter()
                    .map(|s| parse_timestamp(s))
                    .collect::<Result<Vec<_>, _>>()?,
            )
            .with_timezone("UTC"),
        ),
        Ty::Prim(Prim::Str) => Arc::new(StringArray::from(
            cells
                .iter()
                .map(|c| match c {
                    Value::Str(s) => Ok(s.to_string()),
                    other => err(format!("expected a Text, found {}", other.type_name())),
                })
                .collect::<Result<Vec<_>, _>>()?,
        )),
        other => return err(format!("`{other}` cannot be a table column")),
    })
}

fn text_cells(cells: &[Value]) -> Result<Vec<Arc<str>>, RuntimeError> {
    cells
        .iter()
        .map(|c| match c {
            Value::Str(s) => Ok(s.clone()),
            other => err(format!("expected a Text, found {}", other.type_name())),
        })
        .collect()
}

/// A column of `T?`: the `None` cells become nulls. They are built as a placeholder value of the
/// element type first, then masked by the validity bitmap.
fn build_nullable(inner: &Ty, cells: &[Value]) -> Result<ArrayRef, RuntimeError> {
    let placeholder = match inner {
        Ty::Prim(Prim::F32 | Prim::F64) => Value::Float(0.0),
        Ty::Prim(Prim::Bool) => Value::Bool(false),
        Ty::Prim(Prim::Str) => Value::str(""),
        Ty::Prim(Prim::Date) => Value::str("1970-01-01"),
        Ty::Prim(Prim::Timestamp) => Value::str("1970-01-01T00:00:00Z"),
        _ => Value::Int(0),
    };
    let mut valid = Vec::with_capacity(cells.len());
    let mut plain = Vec::with_capacity(cells.len());
    for c in cells {
        match c {
            Value::Enum(e) if e.name == "Option" => match e.fields.first() {
                Some(v) => {
                    valid.push(true);
                    plain.push(v.clone());
                }
                None => {
                    valid.push(false);
                    plain.push(placeholder.clone());
                }
            },
            other => {
                return err(format!("expected an Option, found {}", other.type_name()));
            }
        }
    }
    let array = build_column(inner, &plain)?;
    let data = array
        .to_data()
        .into_builder()
        .nulls(Some(NullBuffer::from(valid)))
        .build()
        .map_err(io("building the table"))?;
    Ok(make_array(data))
}

/// The Telvax column type for an Arrow type, when there is one.
fn ty_of_arrow(dt: &DataType) -> Option<Ty> {
    Some(Ty::Prim(match dt {
        DataType::Int8 => Prim::I8,
        DataType::Int16 => Prim::I16,
        DataType::Int32 => Prim::I32,
        DataType::Int64 => Prim::I64,
        DataType::UInt8 => Prim::U8,
        DataType::UInt16 => Prim::U16,
        DataType::UInt32 => Prim::U32,
        DataType::UInt64 => Prim::U64,
        DataType::Float32 => Prim::F32,
        DataType::Float64 => Prim::F64,
        DataType::Boolean => Prim::Bool,
        DataType::Utf8 | DataType::LargeUtf8 => Prim::Str,
        DataType::Date32 | DataType::Date64 => Prim::Date,
        DataType::Timestamp(..) => Prim::Timestamp,
        _ => return None,
    }))
}

/// The columns of the file at `path`, read from the file itself: the Parquet and Arrow IPC
/// schemas, or for a CSV the header and the values (every row is read; a column with an empty
/// value becomes optional). The format comes from the extension.
pub fn infer_schema(path: &str) -> Result<Vec<(String, Ty)>, RuntimeError> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let schema = match ext.as_str() {
        "csv" => infer_csv_schema(path)?,
        "arrow" | "ipc" | "feather" => ipc_batches(path)?.0,
        #[cfg(feature = "tables")]
        "parquet" => parquet_batches(path, Some(1))?.0,
        #[cfg(not(feature = "tables"))]
        "parquet" => return err("reading Parquet is not available in this build"),
        _ => {
            return err(format!(
                "cannot tell the format of `{path}`; use a `.csv`, `.parquet` or `.arrow` file"
            ));
        }
    };
    schema
        .fields()
        .iter()
        .map(|f| {
            let ty = ty_of_arrow(f.data_type()).ok_or_else(|| {
                RuntimeError::new(format!(
                    "column `{}` has the type {}, which a Table column cannot have",
                    f.name(),
                    f.data_type()
                ))
            })?;
            let ty = if f.is_nullable() {
                Ty::Option(Box::new(ty))
            } else {
                ty
            };
            Ok((f.name().clone(), ty))
        })
        .collect()
}

fn infer_csv_schema(path: &str) -> Result<Arc<Schema>, RuntimeError> {
    use arrow::csv::reader::Format;
    let open = || File::open(path).map_err(io(&format!("cannot open `{path}`")));
    let (inferred, _) = Format::default()
        .with_header(true)
        .infer_schema(open()?, None)
        .map_err(io("reading CSV"))?;
    // Arrow marks every inferred column nullable; keep that only where a value is empty.
    let nullable = Arc::new(inferred);
    let reader = arrow::csv::ReaderBuilder::new(nullable.clone())
        .with_header(true)
        .build(open()?)
        .map_err(io("reading CSV"))?;
    let mut empty = vec![false; nullable.fields().len()];
    for batch in reader {
        let batch = batch.map_err(io("reading CSV"))?;
        for (i, col) in batch.columns().iter().enumerate() {
            empty[i] |= col.null_count() > 0;
        }
    }
    Ok(Arc::new(Schema::new(
        nullable
            .fields()
            .iter()
            .zip(empty)
            .map(|(f, e)| f.as_ref().clone().with_nullable(e))
            .collect::<Vec<_>>(),
    )))
}

/// `type <name>:` with one line per column, ready to paste into a `.tvx` file.
pub fn schema_source(name: &str, fields: &[(String, Ty)]) -> Result<String, RuntimeError> {
    let mut out = format!("type {name}:\n");
    for (col, ty) in fields {
        let ident = col.chars().all(|c| c.is_alphanumeric() || c == '_')
            && !col.starts_with(|c: char| c.is_ascii_digit())
            && !col.is_empty();
        if !ident {
            return err(format!(
                "column `{col}` cannot be a field name; rename it in the file (letters, digits and `_`, not starting with a digit)"
            ));
        }
        out.push_str(&format!("    {col}: {ty}\n"));
    }
    if fields.is_empty() {
        return err("the file has no columns");
    }
    Ok(out)
}

/// Reorders / casts `batch` to the columns of `fields` (matched by name).
pub(crate) fn conform(
    batch: &RecordBatch,
    fields: &[(String, Ty)],
) -> Result<RecordBatch, RuntimeError> {
    let schema = schema_of(fields)?;
    let mut columns = Vec::with_capacity(fields.len());
    for (name, ty) in fields {
        let idx = batch
            .schema()
            .index_of(name)
            .map_err(|_| RuntimeError::new(format!("the data has no column `{name}`")))?;
        let want = arrow_type(ty)?;
        let src = batch.column(idx);
        // When the Parquet/Arrow decoder already produced the column's exact compact type,
        // keep its buffer (and null bitmap) as-is instead of going through the cast kernel.
        let col = if src.data_type() == &want {
            src.clone()
        } else {
            cast(src, &want).map_err(|e| {
                RuntimeError::new(format!("column `{name}` cannot be read as {want}: {e}"))
            })?
        };
        if col.null_count() > 0 && !matches!(ty, Ty::Option(_)) {
            return err(format!(
                "column `{name}` contains empty values; declare it `{ty}?` to allow them"
            ));
        }
        columns.push(col);
    }
    RecordBatch::try_new(schema, columns).map_err(io("building the table"))
}

/// Test hook: cap the bytes a lazy table may decode from its source. `None` removes the cap,
/// which is the normal setting. The counter is per thread so parallel tests do not share it.
pub fn set_lazy_byte_budget(bytes: Option<usize>) {
    LAZY_BUDGET.with(|b| *b.borrow_mut() = bytes);
    LAZY_BYTES.with(|n| n.set(0));
}

thread_local! {
    static LAZY_BUDGET: std::cell::RefCell<Option<usize>> = const { std::cell::RefCell::new(None) };
    static LAZY_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Charge the decoded bytes of one batch to the current thread's budget.
fn charge_batch(batch: &RecordBatch) -> Result<(), RuntimeError> {
    LAZY_BUDGET.with(|limit| {
        let Some(max) = *limit.borrow() else {
            return Ok(());
        };
        let bytes: usize = batch.columns().iter().map(|c| c.get_buffer_memory_size()).sum();
        let used = LAZY_BYTES.with(|n| {
            let used = n.get().saturating_add(bytes);
            n.set(used);
            used
        });
        if used > max {
            err(format!(
                "lazy table memory budget exceeded: {used} bytes decoded with a limit of {max} bytes; use a smaller batch size or a bounded take"
            ))
        } else {
            Ok(())
        }
    })
}

/// The batches of a source, opened on demand. Reopening on every forcing point keeps the value
/// re-usable and means an unforsed table holds no file handle or decoded data.
#[allow(clippy::large_enum_variant)]
enum LazyBatches {
    Csv {
        path: String,
        reader: arrow::csv::Reader<File>,
    },
    #[cfg(feature = "tables")]
    Parquet {
        path: String,
        reader: parquet::arrow::arrow_reader::ParquetRecordBatchReader,
    },
}

impl LazyBatches {
    fn open(lazy: &LazyTableVal) -> Result<Self, RuntimeError> {
        match &lazy.source {
            LazySource::Csv(path) => {
                let spec = csv_spec(path, &lazy.fields)?;
                let reader = open_csv(path, &spec, lazy.batch_rows)?;
                Ok(Self::Csv {
                    path: path.clone(),
                    reader,
                })
            }
            LazySource::Parquet(path) => {
                #[cfg(feature = "tables")]
                {
                    let reader = open_parquet(path, lazy.batch_rows)?;
                    Ok(Self::Parquet {
                        path: path.clone(),
                        reader,
                    })
                }
                #[cfg(not(feature = "tables"))]
                {
                    let _ = (path, lazy);
                    unavailable("Parquet")
                }
            }
        }
    }
}

impl Iterator for LazyBatches {
    type Item = Result<RecordBatch, RuntimeError>;

    fn next(&mut self) -> Option<Self::Item> {
        let (path, next) = match self {
            Self::Csv { path, reader } => (
                path.as_str(),
                reader.next().map(|r| r.map_err(|e| csv_error(path, e))),
            ),
            #[cfg(feature = "tables")]
            Self::Parquet { path, reader } => (
                path.as_str(),
                reader.next().map(|r| r.map_err(io("reading Parquet"))),
            ),
        };
        match next {
            None => None,
            Some(Ok(batch)) => Some(charge_batch(&batch).map(|()| batch)),
            Some(Err(e)) => {
                let _ = path;
                Some(Err(e))
            }
        }
    }
}

/// Apply the ordered transforms to the rows of one in-flight batch, handing each surviving row
/// to `sink`. A `take` stops the stream as soon as its last stage has all the rows it needs.
fn stream_lazy(
    interp: &Interp,
    lazy: &LazyTableVal,
    mut sink: impl FnMut(Value),
) -> Result<(), RuntimeError> {
    let last_take = lazy
        .transforms
        .iter()
        .rposition(|t| matches!(t, LazyTransform::Take(_)));
    if let Some(i) = last_take
        && let LazyTransform::Take(n) = &lazy.transforms[i]
        && *n == 0
    {
        return Ok(());
    }
    let mut counts = vec![0usize; lazy.transforms.len()];
    for batch in LazyBatches::open(lazy)? {
        let batch = batch?;
        let batch = conform(&batch, &lazy.fields)?;
        let table = TableVal::new(lazy.schema.clone(), batch);
        for i in 0..table.rows() {
            let mut row = table.row(i)?;
            let mut dropped = false;
            for (j, transform) in lazy.transforms.iter().enumerate() {
                match transform {
                    LazyTransform::Take(n) => {
                        if counts[j] >= *n {
                            dropped = true;
                            break;
                        }
                        counts[j] += 1;
                    }
                    LazyTransform::Filter(f) => match interp.apply(f, vec![row.clone()])? {
                        Value::Bool(true) => {}
                        Value::Bool(false) => {
                            dropped = true;
                            break;
                        }
                        other => {
                            return err(format!("filter predicate returned {}", other.type_name()));
                        }
                    },
                    LazyTransform::Map(f) => {
                        row = interp.apply(f, vec![row])?;
                    }
                }
            }
            if !dropped {
                sink(row);
            }
        }
        if let Some(i) = last_take
            && let LazyTransform::Take(n) = &lazy.transforms[i]
            && counts[i] >= *n
        {
            break;
        }
    }
    Ok(())
}

/// The rows a lazy table produces, cached in the value after the first forcing point.
pub(crate) fn lazy_rows(interp: &Interp, lazy: &LazyTableVal) -> Result<Vec<Value>, RuntimeError> {
    if let Some(rows) = lazy.rows.lock().unwrap().as_ref() {
        return Ok(rows.clone());
    }
    let mut rows = Vec::new();
    stream_lazy(interp, lazy, |row| rows.push(row))?;
    *lazy.rows.lock().unwrap() = Some(rows.clone());
    Ok(rows)
}

/// Count the surviving rows by streaming, without keeping them.
pub(crate) fn lazy_len(interp: &Interp, lazy: &LazyTableVal) -> Result<usize, RuntimeError> {
    if let Some(rows) = lazy.rows.lock().unwrap().as_ref() {
        return Ok(rows.len());
    }
    if let Some(n) = lazy.count.lock().unwrap().as_ref() {
        return Ok(*n);
    }
    let mut n = 0usize;
    stream_lazy(interp, lazy, |_| n += 1)?;
    *lazy.count.lock().unwrap() = Some(n);
    Ok(n)
}

/// The only forcing point that holds the whole result as an eager table.
pub(crate) fn force_table(
    interp: &Interp,
    lazy: &LazyTableVal,
) -> Result<Arc<TableVal>, RuntimeError> {
    let rows = lazy_rows(interp, lazy)?;
    let batch = rows_to_batch(&lazy.fields, &rows)?;
    Ok(Arc::new(TableVal::new(lazy.schema.clone(), batch)))
}

/// `std.tensor.from_table(t)`: converts the numeric columns of a `Table` into `[N, D]` f64 tensor.
pub(crate) fn to_tensor(v: &Value) -> Result<Value, RuntimeError> {
    let Value::Table(t) = v else {
        return err("std.tensor.from_table expects a Table");
    };
    let b = t.batch()?;
    let n = b.num_rows();
    let cols = b.num_columns();
    let mut flat = vec![0.0_f64; n * cols];
    for (j, col) in b.columns().iter().enumerate() {
        let arr = arrow::compute::cast(col, &DataType::Float64).map_err(|e| {
            RuntimeError::new(format!(
                "std.tensor.from_table: column {j} is not numeric: {e}"
            ))
        })?;
        let vals = arr
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .expect("cast to f64");
        for (i, &x) in vals.values().iter().enumerate() {
            flat[i * cols + j] = x;
        }
    }
    Ok(Value::Tensor(std::sync::Arc::new(
        crate::value::TensorVal::from_f64(vec![n, cols], flat),
    )))
}

/// Every other table operation forces a lazy table through the same path as an eager one.
fn want_table(interp: &Interp, v: &Value) -> Result<Arc<TableVal>, RuntimeError> {
    match v {
        Value::Table(t) => Ok(t.clone()),
        Value::LazyTable(t) => force_table(interp, t),
        other => err(format!("expected a Table, found {}", other.type_name())),
    }
}

pub(crate) fn want_str(v: &Value) -> Result<Arc<str>, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        other => err(format!("expected a Text, found {}", other.type_name())),
    }
}

fn schema_name(result: &Ty, what: &str) -> Result<String, RuntimeError> {
    match result {
        Ty::Table(s) => Ok(s.clone()),
        _ => err(format!("`{what}` needs a statically known result type")),
    }
}

fn fields_of<'a>(interp: &'a Interp, name: &str) -> Result<&'a [(String, Ty)], RuntimeError> {
    interp
        .struct_fields(name)
        .ok_or_else(|| RuntimeError::new(format!("unknown type `{name}`")))
}

fn table(schema: String, batch: RecordBatch) -> Res {
    Ok(Value::Table(Arc::new(TableVal::new(schema, batch))))
}

/// The header line of a CSV file: the names of its columns.
fn csv_header(path: &str) -> Result<Vec<String>, RuntimeError> {
    use arrow::csv::reader::Format;
    let file = File::open(path).map_err(io(&format!("cannot open `{path}`")))?;
    let (schema, _) = Format::default()
        .with_header(true)
        .infer_schema(file, Some(1))
        .map_err(io("reading CSV"))?;
    Ok(schema.fields().iter().map(|f| f.name().clone()).collect())
}

/// What is needed to open a CSV file as batches: the declared file schema and the projection
/// onto the columns named by the row type. Both are read from the header and the type only, so
/// keeping a spec does not decode any data.
#[derive(Clone)]
struct CsvSpec {
    schema: Arc<Schema>,
    read_schema: Arc<Schema>,
    projection: Option<Vec<usize>>,
}

/// The header and the row type decide the file schema and which columns are read, in any order.
///
/// A file whose header does not have every name of `fields` but has as many columns as `fields`
/// is read by position, as it always was.
fn csv_spec(path: &str, fields: &[(String, Ty)]) -> Result<CsvSpec, RuntimeError> {
    let header = csv_header(path)?;
    let by_name = fields.iter().all(|(n, _)| header.contains(n));
    // The columns of the file, in file order: the declared type of a column the type names, and
    // text for the rest (not read). Every column is nullable so `conform` can report an empty
    // value in a required column with the Telvax type, instead of Arrow's message.
    let (file_fields, projection): (Vec<Field>, Option<Vec<usize>>) = if by_name {
        let declared = schema_of(fields)?;
        let mut projection = Vec::with_capacity(fields.len());
        let file_fields = header
            .iter()
            .enumerate()
            .map(|(i, name)| match declared.field_with_name(name) {
                Ok(f) => {
                    projection.push(i);
                    f.clone().with_nullable(true)
                }
                Err(_) => Field::new(name, DataType::Utf8, true),
            })
            .collect();
        (file_fields, Some(projection))
    } else if header.len() == fields.len() {
        let positional = schema_of(fields)?
            .fields()
            .iter()
            .map(|f| f.as_ref().clone().with_nullable(true))
            .collect();
        (positional, None)
    } else {
        let missing = fields
            .iter()
            .find(|(n, _)| !header.contains(n))
            .map(|(n, _)| n.as_str())
            .unwrap_or("");
        return err(format!(
            "the file `{path}` has no column `{missing}`; its columns are {}",
            header.join(", ")
        ));
    };
    let schema = Arc::new(Schema::new(file_fields));
    let read_schema = match &projection {
        Some(p) => Arc::new(schema.project(p).map_err(io("reading CSV"))?),
        None => schema.clone(),
    };
    Ok(CsvSpec {
        schema,
        read_schema,
        projection,
    })
}

/// Open a CSV reader for one pass over a file. No batch is decoded until the reader is advanced.
fn open_csv(
    path: &str,
    spec: &CsvSpec,
    size: usize,
) -> Result<arrow::csv::Reader<File>, RuntimeError> {
    let file = File::open(path).map_err(io(&format!("cannot open `{path}`")))?;
    let mut builder = arrow::csv::ReaderBuilder::new(spec.schema.clone())
        .with_header(true)
        .with_batch_size(size);
    if let Some(p) = &spec.projection {
        builder = builder.with_projection(p.clone());
    }
    builder.build(file).map_err(io("reading CSV"))
}

/// The rows of a CSV file in batches of at most `size` rows (not yet conformed to `fields`).
fn csv_batches(
    path: &str,
    fields: &[(String, Ty)],
    size: usize,
) -> Result<(Arc<Schema>, Vec<RecordBatch>), RuntimeError> {
    let spec = csv_spec(path, fields)?;
    let reader = open_csv(path, &spec, size)?;
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| csv_error(path, e))?;
    Ok((spec.read_schema, batches))
}

/// A CSV error with the name of the file; Arrow's message says the column by number.
fn csv_error(path: &str, e: arrow::error::ArrowError) -> RuntimeError {
    RuntimeError::new(format!("reading CSV `{path}`: {e}"))
}

/// The rows per chunk: at least one.
fn chunk_size(v: &Value) -> Result<usize, RuntimeError> {
    match v {
        Value::Int(n) if *n >= 1 => Ok(*n as usize),
        Value::Int(_) => err("the chunk size must be at least 1"),
        other => err(format!(
            "the chunk size must be an integer, found {}",
            other.type_name()
        )),
    }
}

/// `batch` cut into pieces of at most `size` rows. The pieces share its buffers.
fn slices(batch: &RecordBatch, size: usize) -> Vec<RecordBatch> {
    (0..batch.num_rows())
        .step_by(size)
        .map(|start| batch.slice(start, size.min(batch.num_rows() - start)))
        .collect()
}

/// Fast path for plain signed decimal integers; unusual forms fall back to `parse`.
#[inline]
fn parse_csv_i64(cell: &[u8]) -> Option<i64> {
    let (neg, digits) = match cell.first() {
        Some(b'-') => (true, &cell[1..]),
        Some(b'+') => (false, &cell[1..]),
        _ => (false, cell),
    };
    if digits.is_empty() {
        return None;
    }
    let mut v = 0i64;
    for &b in digits {
        if !b.is_ascii_digit() {
            return std::str::from_utf8(cell).ok()?.parse::<i64>().ok();
        }
        v = v.checked_mul(10)?.checked_add(i64::from(b - b'0'))?;
    }
    Some(if neg { -v } else { v })
}

const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Fast path for plain decimal floats (`-?digits(.digits)?`); exponents, NaN and long
/// mantissas fall back to `str::parse` so exact lexical rounding is preserved.
#[inline]
fn parse_csv_f64(cell: &[u8]) -> Option<f64> {
    let (neg, mut rest) = match cell.first() {
        Some(b'-') => (true, &cell[1..]),
        Some(b'+') => (false, &cell[1..]),
        _ => (false, cell),
    };
    if rest.is_empty() {
        return None;
    }
    let mut mant = 0u64;
    let mut frac = 0usize;
    let mut dot = false;
    let mut digits = 0usize;
    while !rest.is_empty() {
        let b = rest[0];
        if b == b'.' && !dot {
            dot = true;
            rest = &rest[1..];
            continue;
        }
        if !b.is_ascii_digit() {
            return std::str::from_utf8(cell).ok()?.parse::<f64>().ok();
        }
        digits += 1;
        if digits > 15 {
            return std::str::from_utf8(cell).ok()?.parse::<f64>().ok();
        }
        mant = mant * 10 + u64::from(b - b'0');
        if dot {
            frac += 1;
        }
        rest = &rest[1..];
    }
    if digits == 0 {
        return None;
    }
    let mut v = mant as f64;
    if frac > 0 {
        v /= POW10[frac];
    }
    Some(if neg { -v } else { v })
}

fn fast_csv(path: &str, fields: &[(String, Ty)]) -> Option<Result<RecordBatch, RuntimeError>> {
    use arrow::array::{PrimitiveArray, StringArray};
    use arrow::buffer::{BooleanBuffer, ScalarBuffer};

    enum Col {
        I64(Vec<i64>, Option<Vec<bool>>),
        F64(Vec<f64>, Option<Vec<bool>>),
        Bool(Vec<bool>, Option<Vec<bool>>),
        Text(Vec<Option<String>>),
    }

    impl Col {
        fn new(dt: &DataType) -> Option<Self> {
            Some(match dt {
                DataType::Int64 => Col::I64(Vec::new(), None),
                DataType::Float64 => Col::F64(Vec::new(), None),
                DataType::Boolean => Col::Bool(Vec::new(), None),
                DataType::Utf8 => Col::Text(Vec::new()),
                _ => return None,
            })
        }
        fn push(&mut self, cell: &[u8]) -> Option<()> {
            let empty = cell.is_empty();
            match self {
                Col::I64(v, nulls) => {
                    if empty {
                        nulls.get_or_insert_with(|| vec![true; v.len()]).push(false);
                        v.push(0);
                    } else {
                        if let Some(mask) = nulls.as_mut() {
                            mask.push(true);
                        }
                        v.push(parse_csv_i64(cell)?);
                    }
                }
                Col::F64(v, nulls) => {
                    if empty {
                        nulls.get_or_insert_with(|| vec![true; v.len()]).push(false);
                        v.push(0.0);
                    } else {
                        if let Some(mask) = nulls.as_mut() {
                            mask.push(true);
                        }
                        v.push(parse_csv_f64(cell)?);
                    }
                }
                Col::Bool(v, nulls) => {
                    if empty {
                        nulls.get_or_insert_with(|| vec![true; v.len()]).push(false);
                        v.push(false);
                    } else {
                        let b = match cell.len() {
                            4 if cell.eq_ignore_ascii_case(b"true") => true,
                            5 if cell.eq_ignore_ascii_case(b"false") => false,
                            _ => return None,
                        };
                        if let Some(mask) = nulls.as_mut() {
                            mask.push(true);
                        }
                        v.push(b);
                    }
                }
                Col::Text(v) => {
                    v.push(if empty {
                        None
                    } else {
                        Some(std::str::from_utf8(cell).ok()?.to_string())
                    });
                }
            }
            Some(())
        }
        fn finish(self) -> ArrayRef {
            match self {
                Col::I64(v, nulls) => Arc::new(PrimitiveArray::<arrow::datatypes::Int64Type>::new(
                    ScalarBuffer::from(v),
                    nulls.map(|m| NullBuffer::from(BooleanBuffer::from(m))),
                )),
                Col::F64(v, nulls) => {
                    Arc::new(PrimitiveArray::<arrow::datatypes::Float64Type>::new(
                        ScalarBuffer::from(v),
                        nulls.map(|m| NullBuffer::from(BooleanBuffer::from(m))),
                    ))
                }
                Col::Bool(v, nulls) => Arc::new(arrow::array::BooleanArray::new(
                    BooleanBuffer::from(v),
                    nulls.map(|m| NullBuffer::from(BooleanBuffer::from(m))),
                )),
                Col::Text(v) => Arc::new(StringArray::from(v)),
            }
        }
    }

    let bytes = std::fs::read(path).ok()?;
    if bytes.contains(&b'"') {
        return None;
    }
    let nl = bytes.iter().position(|&b| b == b'\n')?;
    let header_line = bytes[..nl].strip_suffix(b"\r").unwrap_or(&bytes[..nl]);
    let header: Vec<&str> = header_line
        .split(|&b| b == b',')
        .map(|c| std::str::from_utf8(c).ok())
        .collect::<Option<Vec<_>>>()?;
    let mut map = vec![None; header.len()];
    for (fi, (name, _)) in fields.iter().enumerate() {
        let i = header.iter().position(|h| h == name)?;
        map[i] = Some(fi);
    }
    let dtypes: Vec<DataType> = fields
        .iter()
        .map(|(_, ty)| arrow_type(ty))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    let mut cols: Vec<Col> = dtypes.iter().map(Col::new).collect::<Option<Vec<_>>>()?;
    let est = (bytes.len() / header.len().max(1) / 16).clamp(64, 2_000_000);
    for c in &mut cols {
        match c {
            Col::I64(v, _) => v.reserve(est),
            Col::F64(v, _) => v.reserve(est),
            Col::Bool(v, _) => v.reserve(est),
            Col::Text(v) => v.reserve(est),
        }
    }
    let data = &bytes[nl + 1..];
    let mut pos = 0usize;
    while pos < data.len() {
        let len = data[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(data.len() - pos);
        let line = data[pos..pos + len]
            .strip_suffix(b"\r")
            .unwrap_or(&data[pos..pos + len]);
        pos += len + 1;
        if line.is_empty() {
            continue;
        }
        let mut seen = 0usize;
        let mut start = 0usize;
        let mut ci = 0usize;
        loop {
            let stop = line[start..]
                .iter()
                .position(|&b| b == b',')
                .map_or(line.len(), |p| start + p);
            seen += 1;
            if let Some(fi) = map.get(ci).copied().flatten() {
                cols[fi].push(&line[start..stop])?;
            }
            if stop == line.len() {
                break;
            }
            start = stop + 1;
            ci += 1;
        }
        if seen != header.len() {
            return None;
        }
    }
    let arrays: Vec<ArrayRef> = cols.into_iter().map(Col::finish).collect();
    let schema = schema_of(fields).ok()?;
    Some(RecordBatch::try_new(schema, arrays).map_err(io("reading CSV")))
}

/// Decode one column of a plain unquoted CSV into an Arrow array, skipping every other
/// column's bytes. Falls back to the full typed CSV reader on any unusual input, so error
/// messages and edge cases stay identical.
#[cfg(unix)]
/// Read-only memory map of a CSV file, avoiding a full copy of the bytes.
struct CsvMap {
    ptr: *const u8,
    len: usize,
}

#[cfg(unix)]
impl CsvMap {
    fn open(path: &str) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path).ok()?;
        let len = file.metadata().ok()?.len() as usize;
        if len == 0 {
            return None;
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        Some(Self {
            ptr: ptr as *const u8,
            len,
        })
    }
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for CsvMap {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

#[cfg(not(unix))]
struct CsvMap {
    data: Vec<u8>,
}

#[cfg(not(unix))]
impl CsvMap {
    fn open(path: &str) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        if data.is_empty() {
            return None;
        }
        Some(Self { data })
    }
    fn as_slice(&self) -> &[u8] {
        &self.data
    }
}

/// Parse one numeric column of `data[start..end]` (starting at column 0 of a row) with
/// `memchr3` SIMD; returns `None` on quoted or malformed input so the caller falls back.
fn scan_f64_column(data: &[u8], ci: usize, ncols: usize) -> Option<(Vec<f64>, Option<Vec<bool>>)> {
    let est = (data.len() / ncols.max(1) / 16).clamp(64, 2_000_000);
    let mut xs = Vec::with_capacity(est);
    let mut nulls: Option<Vec<bool>> = None;
    let mut pos = 0usize;
    let mut cell_start = 0usize;
    let mut col = 0usize;
    while let Some(off) = memchr::memchr3(b',', b'\n', b'"', &data[pos..]) {
        let at = pos + off;
        let delim = data[at];
        if delim == b'"' {
            return None;
        }
        if col == ci {
            let cell = data[cell_start..at]
                .strip_suffix(b"\r")
                .unwrap_or(&data[cell_start..at]);
            if cell.is_empty() {
                nulls
                    .get_or_insert_with(|| vec![true; xs.len()])
                    .push(false);
                xs.push(0.0);
            } else {
                if let Some(m) = nulls.as_mut() {
                    m.push(true);
                }
                xs.push(parse_csv_f64(cell)?);
            }
        }
        if delim == b'\n' {
            if col + 1 != ncols {
                return None;
            }
            col = 0;
        } else {
            col += 1;
        }
        pos = at + 1;
        cell_start = pos;
    }
    if pos != data.len() || col != 0 {
        return None;
    }
    Some((xs, nulls))
}

/// Decode one column of a plain unquoted CSV into an Arrow array, skipping every other
/// column's bytes. Uses mmap and two threads for large f64 columns, and falls back to the
/// full typed CSV reader on any unusual input so errors and edge cases stay identical.
pub(crate) fn read_csv_column(
    path: &str,
    fields: &[(String, Ty)],
    name: &str,
) -> Result<ArrayRef, RuntimeError> {
    use arrow::array::{PrimitiveArray, StringArray};
    use arrow::buffer::{BooleanBuffer, ScalarBuffer};
    use arrow::datatypes::{Float64Type, Int64Type};

    let parsed = (|| -> Option<ArrayRef> {
        let map = CsvMap::open(path)?;
        let bytes = map.as_slice();
        let nl = memchr::memchr(b'\n', bytes)?;
        let header_line = bytes[..nl].strip_suffix(b"\r").unwrap_or(&bytes[..nl]);
        let header: Vec<&[u8]> = header_line.split(|&b| b == b',').collect();
        let ci = header.iter().position(|h| *h == name.as_bytes())?;
        let ncols = header.len();
        let ty = fields.iter().find(|(n, _)| n == name).map(|(_, t)| t)?;
        let dt = arrow_type(ty).ok()?;
        let data = &bytes[nl + 1..];

        let nulls_array =
            |nulls: Option<Vec<bool>>| nulls.map(|m| NullBuffer::from(BooleanBuffer::from(m)));
        macro_rules! single_scan {
            ($v:ident, $parse:ident, $arr:ty, $zero:expr) => {{
                let mut $v: Vec<_> = Vec::new();
                let mut nulls: Option<Vec<bool>> = None;
                let mut pos = 0usize;
                let mut cell_start = 0usize;
                let mut col = 0usize;
                while let Some(off) = memchr::memchr3(b',', b'\n', b'"', &data[pos..]) {
                    let at = pos + off;
                    let delim = data[at];
                    if delim == b'"' {
                        return None;
                    }
                    if col == ci {
                        let cell = data[cell_start..at]
                            .strip_suffix(b"\r")
                            .unwrap_or(&data[cell_start..at]);
                        if cell.is_empty() {
                            nulls
                                .get_or_insert_with(|| vec![true; $v.len()])
                                .push(false);
                            $v.push($zero);
                        } else {
                            if let Some(m) = nulls.as_mut() {
                                m.push(true);
                            }
                            $v.push($parse(cell)?);
                        }
                    }
                    if delim == b'\n' {
                        if col + 1 != ncols {
                            return None;
                        }
                        col = 0;
                    } else {
                        col += 1;
                    }
                    pos = at + 1;
                    cell_start = pos;
                }
                if pos != data.len() || col != 0 {
                    return None;
                }
                Some(Arc::new(PrimitiveArray::<$arr>::new(
                    ScalarBuffer::from($v),
                    nulls_array(nulls),
                )) as ArrayRef)
            }};
        }
        match dt {
            DataType::Float64 if data.len() >= 1 << 20 => {
                // Two cores parse disjoint line-aligned halves, then join in order.
                let mid = memchr::memchr(b'\n', &data[data.len() / 2..])
                    .map(|p| data.len() / 2 + p + 1)
                    .unwrap_or(data.len());
                let (left, right) = std::thread::scope(|scope| {
                    let a = scope.spawn(|| scan_f64_column(&data[..mid], ci, ncols));
                    let b = scan_f64_column(&data[mid..], ci, ncols);
                    (a.join().ok().and_then(|r| r), b)
                });
                let (mut xs, mut nulls) = left?;
                let (rx, rn) = right?;
                if let Some(rm) = rn {
                    let lm = nulls.get_or_insert_with(|| vec![true; xs.len()]);
                    lm.extend(rm);
                } else if let Some(lm) = nulls.as_mut() {
                    lm.extend(std::iter::repeat_n(true, rx.len()));
                }
                xs.extend(rx);
                Some(Arc::new(PrimitiveArray::<Float64Type>::new(
                    ScalarBuffer::from(xs),
                    nulls_array(nulls),
                )) as ArrayRef)
            }
            DataType::Float64 => single_scan!(v, parse_csv_f64, Float64Type, 0.0),
            DataType::Int64 => single_scan!(v, parse_csv_i64, Int64Type, 0),
            DataType::Boolean => {
                let mut v: Vec<bool> = Vec::new();
                let mut nulls: Option<Vec<bool>> = None;
                let mut pos = 0usize;
                let mut cell_start = 0usize;
                let mut col = 0usize;
                while let Some(off) = memchr::memchr3(b',', b'\n', b'"', &data[pos..]) {
                    let at = pos + off;
                    let delim = data[at];
                    if delim == b'"' {
                        return None;
                    }
                    if col == ci {
                        let cell = data[cell_start..at]
                            .strip_suffix(b"\r")
                            .unwrap_or(&data[cell_start..at]);
                        if cell.is_empty() {
                            nulls.get_or_insert_with(|| vec![true; v.len()]).push(false);
                            v.push(false);
                        } else {
                            let b = match cell.len() {
                                4 if cell.eq_ignore_ascii_case(b"true") => true,
                                5 if cell.eq_ignore_ascii_case(b"false") => false,
                                _ => return None,
                            };
                            if let Some(m) = nulls.as_mut() {
                                m.push(true);
                            }
                            v.push(b);
                        }
                    }
                    if delim == b'\n' {
                        if col + 1 != ncols {
                            return None;
                        }
                        col = 0;
                    } else {
                        col += 1;
                    }
                    pos = at + 1;
                    cell_start = pos;
                }
                if pos != data.len() || col != 0 {
                    return None;
                }
                Some(Arc::new(arrow::array::BooleanArray::new(
                    BooleanBuffer::from(v),
                    nulls_array(nulls),
                )) as ArrayRef)
            }
            DataType::Utf8 => {
                let mut v: Vec<Option<String>> = Vec::new();
                let mut pos = 0usize;
                let mut cell_start = 0usize;
                let mut col = 0usize;
                while let Some(off) = memchr::memchr3(b',', b'\n', b'"', &data[pos..]) {
                    let at = pos + off;
                    let delim = data[at];
                    if delim == b'"' {
                        return None;
                    }
                    if col == ci {
                        let cell = data[cell_start..at]
                            .strip_suffix(b"\r")
                            .unwrap_or(&data[cell_start..at]);
                        v.push(if cell.is_empty() {
                            None
                        } else {
                            Some(std::str::from_utf8(cell).ok()?.to_string())
                        });
                    }
                    if delim == b'\n' {
                        if col + 1 != ncols {
                            return None;
                        }
                        col = 0;
                    } else {
                        col += 1;
                    }
                    pos = at + 1;
                    cell_start = pos;
                }
                if pos != data.len() || col != 0 {
                    return None;
                }
                Some(Arc::new(StringArray::from(v)) as ArrayRef)
            }
            _ => None,
        }
    })();
    match parsed {
        Some(col) => Ok(col),
        None => {
            let batch = read_csv(path, fields)?;
            let idx = batch
                .schema()
                .index_of(name)
                .map_err(|_| RuntimeError::new(format!("the data has no column `{name}`")))?;
            Ok(batch.column(idx).clone())
        }
    }
}

pub(crate) fn read_csv(path: &str, fields: &[(String, Ty)]) -> Result<RecordBatch, RuntimeError> {
    if let Some(fast) = fast_csv(path, fields) {
        return fast.and_then(|batch| conform(&batch, fields));
    }
    let (schema, batches) = csv_batches(path, fields, 1 << 20)?;
    let all = concat_batches(&schema, &batches).map_err(io("reading CSV"))?;
    conform(&all, fields)
}

/// `std.table.read_json(path, multiline?)`: lê NDJSON, um array JSON ou arquivos JSON
/// individuais (Spark `multiline=True`, `co036`/`co050`) para a `Table[Row]` declarada.
#[cfg(feature = "tables")]
fn read_json(
    path: &str,
    fields: &[(String, Ty)],
    multiline: bool,
) -> Result<RecordBatch, RuntimeError> {
    use arrow::datatypes::Schema;
    use arrow_json::ReaderBuilder;

    let mut lines = String::new();
    let mut files = Vec::new();
    fn collect_json(
        dir: &std::path::Path,
        out: &mut Vec<std::path::PathBuf>,
    ) -> Result<(), RuntimeError> {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .map_err(io("listing JSON directory"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_json(&p, out)?;
            } else if p
                .extension()
                .is_some_and(|ext| ext == "json" || ext == "ndjson")
            {
                out.push(p);
            }
        }
        Ok(())
    }
    if std::path::Path::new(path).is_dir() {
        collect_json(std::path::Path::new(path), &mut files)?;
    } else {
        files.push(std::path::PathBuf::from(path));
    }
    for file in &files {
        let raw = std::fs::read_to_string(file).map_err(io("reading JSON"))?;
        if multiline {
            let value: serde_json::Value =
                serde_json::from_str(&raw).map_err(io("parsing JSON"))?;
            match value {
                serde_json::Value::Array(items) => {
                    for item in items {
                        lines.push_str(&serde_json::to_string(&item).map_err(io("JSON"))?);
                        lines.push('\n');
                    }
                }
                other => {
                    lines.push_str(&serde_json::to_string(&other).map_err(io("JSON"))?);
                    lines.push('\n');
                }
            }
        } else {
            lines.push_str(&raw);
            if !raw.ends_with('\n') {
                lines.push('\n');
            }
        }
    }

    let arrow_fields: Vec<arrow::datatypes::Field> = fields
        .iter()
        .map(|(name, ty)| Ok(arrow::datatypes::Field::new(name, arrow_type(ty)?, true)))
        .collect::<Result<_, RuntimeError>>()?;
    let schema = Arc::new(Schema::new(arrow_fields));
    let mut decoder = ReaderBuilder::new(schema.clone())
        .build_decoder()
        .map_err(io("preparing JSON decoder"))?;
    // O `TapeDecoder` para no `batch_size` (1024 linhas) e devolve os bytes consumidos;
    // `flush()` materializa esse lote e reinicia o tape para o próximo.
    let bytes = lines.as_bytes();
    let mut off = 0;
    let mut out = Vec::new();
    loop {
        let consumed = decoder.decode(&bytes[off..]).map_err(io("decoding JSON"))?;
        off += consumed;
        if let Some(batch) = decoder.flush().map_err(io("flushing JSON"))? {
            out.push(batch);
        }
        if off >= bytes.len() || consumed == 0 {
            break;
        }
    }
    let all = concat_batches(&schema, &out).map_err(io("concatenating JSON"))?;
    conform(&all, fields)
}

/// The first line of a CSV, for an error about a header that is really data.
fn csv_first_line(path: &str) -> String {
    use std::io::BufRead;
    let Ok(file) = File::open(path) else {
        return String::new();
    };
    let mut line = String::new();
    let _ = std::io::BufReader::new(file).read_line(&mut line);
    line.trim_end_matches(['\r', '\n']).to_string()
}

/// `std.frame.read_csv(path, columns?)`: the columns and their types are read from the file
/// itself, so a program needs no declared row type (RFC 0034). When the caller names the
/// expected columns, a missing header is an error at read time instead of a failed field lookup
/// much later (often `unwrap` on `None`).
pub fn frame_read_csv(
    path: &str,
    expected: Option<&[String]>,
) -> Result<RecordBatch, RuntimeError> {
    let header = csv_header(path)?;
    if let Some(want) = expected {
        let missing: Vec<&str> = want
            .iter()
            .map(String::as_str)
            .filter(|c| !header.iter().any(|h| h == c))
            .collect();
        if !missing.is_empty() {
            return err(format!(
                "{path}: expected a header row with columns {}; found `{}`",
                want.join(","),
                csv_first_line(path)
            ));
        }
    }
    let fields = infer_schema(path)?;
    read_csv(path, &fields)
}

/// `std.frame.from_image_dir(path, classes?, limit?)`: a frame of `file,label` rows from a folder
/// whose immediate subdirectories are classes (RFC 0045, #588). Labels are folder names; files are
/// sorted by name and capped per class. No image is decoded here, so a 5000-image split stays a
/// list of paths until a program preprocesses them.
pub fn frame_from_image_dir(
    path: &str,
    classes: Option<&[String]>,
    limit: usize,
) -> Result<RecordBatch, RuntimeError> {
    let root = std::path::Path::new(path);
    if !root.is_dir() {
        return err(format!(
            "std.frame.from_image_dir: `{path}` is not a directory"
        ));
    }
    let read = |dir: &std::path::Path| {
        std::fs::read_dir(dir).map_err(|e| {
            RuntimeError::new(format!(
                "std.frame.from_image_dir: cannot read `{}`: {e}",
                dir.display()
            ))
        })
    };
    let class_names: Vec<String> = match classes {
        Some(cs) => cs.to_vec(),
        None => {
            let mut names = Vec::new();
            for entry in read(root)? {
                let entry = entry.map_err(|e| {
                    RuntimeError::new(format!(
                        "std.frame.from_image_dir: cannot read `{path}`: {e}"
                    ))
                })?;
                if entry.path().is_dir() {
                    names.push(entry.file_name().to_string_lossy().into_owned());
                }
            }
            names.sort();
            if names.is_empty() {
                return err(format!(
                    "std.frame.from_image_dir: `{path}` has no class folders; expected `{path}/<class>/*.jpg` (a flat layout needs a CSV)"
                ));
            }
            names
        }
    };
    let mut files: Vec<String> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    for class in &class_names {
        let dir = root.join(class);
        if !dir.is_dir() {
            return err(format!(
                "std.frame.from_image_dir: class `{class}` is not a directory under `{path}`"
            ));
        }
        let mut names = Vec::new();
        for entry in read(&dir)? {
            let entry = entry.map_err(|e| {
                RuntimeError::new(format!(
                    "std.frame.from_image_dir: cannot read `{}`: {e}",
                    dir.display()
                ))
            })?;
            if !entry.path().is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let ext = std::path::Path::new(&name)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "jpg" | "jpeg" | "png") {
                names.push(name);
            }
        }
        names.sort();
        if limit > 0 {
            names.truncate(limit);
        }
        for name in names {
            files.push(format!("{}/{class}/{name}", path.trim_end_matches('/')));
            labels.push(class.clone());
        }
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("file", DataType::Utf8, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let file_col = Arc::new(StringArray::from(files)) as ArrayRef;
    let label_col = Arc::new(StringArray::from(labels)) as ArrayRef;
    RecordBatch::try_new(schema, vec![file_col, label_col]).map_err(io("std.frame.from_image_dir"))
}

fn write_csv(t: &TableVal, path: &str) -> Result<(), RuntimeError> {
    let file = File::create(path).map_err(io(&format!("cannot create `{path}`")))?;
    let mut w = arrow::csv::WriterBuilder::new()
        .with_header(true)
        .build(file);
    w.write(t.batch()?).map_err(io("writing CSV"))
}

/// Arrow IPC file (Feather v2). The file is memory-mapped and the columns point into the mapping,
/// so nothing is copied for a file with one batch and no compression. The file must not be
/// truncated or rewritten while a table read from it is alive.
fn read_ipc(path: &str, fields: &[(String, Ty)]) -> Result<RecordBatch, RuntimeError> {
    let (schema, mut batches) = ipc_batches(path)?;
    // One batch stays zero-copy; several are joined, which copies.
    let all = match batches.len() {
        1 => batches.pop().expect("one batch"),
        _ => concat_batches(&schema, &batches).map_err(io("reading Arrow IPC"))?,
    };
    conform(&all, fields)
}

/// The batches of an Arrow IPC file, as the file stores them.
fn ipc_batches(path: &str) -> Result<(Arc<Schema>, Vec<RecordBatch>), RuntimeError> {
    use arrow::buffer::Buffer;
    use arrow::ipc::convert::fb_to_schema;
    use arrow::ipc::reader::{FileDecoder, read_footer_length};
    use arrow::ipc::root_as_footer;

    let bad = |what: &str| RuntimeError::new(format!("reading Arrow IPC `{path}`: {what}"));
    let file = File::open(path).map_err(io(&format!("cannot open `{path}`")))?;
    // SAFETY: the mapping is read-only. A concurrent truncation by another process can make a
    // read fault, which is the same hazard as any memory-mapped file (documented on this fn).
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(io("mapping the file"))?;
    let buffer = Buffer::from(bytes::Bytes::from_owner(map));

    let trailer = buffer
        .len()
        .checked_sub(10)
        .ok_or_else(|| bad("the file is too short to be an Arrow IPC file"))?;
    let footer_len = read_footer_length(buffer[trailer..].try_into().expect("10 bytes"))
        .map_err(|e| bad(&e.to_string()))?;
    let footer_start = trailer
        .checked_sub(footer_len)
        .ok_or_else(|| bad("the footer is longer than the file"))?;
    let footer = root_as_footer(&buffer[footer_start..trailer])
        .map_err(|e| bad(&format!("invalid footer: {e}")))?;
    let schema = Arc::new(fb_to_schema(
        footer
            .schema()
            .ok_or_else(|| bad("the footer has no schema"))?,
    ));
    let block_data = |block: &arrow::ipc::Block| {
        let (offset, len) = (
            block.offset(),
            block.bodyLength() + i64::from(block.metaDataLength()),
        );
        match (usize::try_from(offset), usize::try_from(len)) {
            (Ok(o), Ok(l)) if o.checked_add(l).is_some_and(|end| end <= footer_start) => {
                Ok(buffer.slice_with_length(o, l))
            }
            _ => Err(bad("a block lies outside the file")),
        }
    };

    let mut decoder = FileDecoder::new(schema.clone(), footer.version());
    for block in footer.dictionaries().iter().flatten() {
        decoder
            .read_dictionary(block, &block_data(block)?)
            .map_err(|e| bad(&e.to_string()))?;
    }
    let mut batches = Vec::new();
    for block in footer.recordBatches().iter().flatten() {
        if let Some(b) = decoder
            .read_record_batch(block, &block_data(block)?)
            .map_err(|e| bad(&e.to_string()))?
        {
            batches.push(b);
        }
    }
    Ok((schema, batches))
}

/// Writes an Arrow IPC file (Feather v2), which PyArrow, Polars and pandas read.
fn write_ipc(t: &TableVal, path: &str) -> Result<(), RuntimeError> {
    let file = File::create(path).map_err(io(&format!("cannot create `{path}`")))?;
    let mut w = arrow::ipc::writer::FileWriter::try_new(file, t.batch()?.schema().as_ref())
        .map_err(io("writing Arrow IPC"))?;
    w.write(t.batch()?).map_err(io("writing Arrow IPC"))?;
    w.finish().map_err(io("writing Arrow IPC"))
}

/// A Parquet reader for one pass over a file. Re-opening it reads the footer and the row groups
/// on demand, never holding a batch until the reader is advanced.
#[cfg(feature = "tables")]
fn open_parquet(
    path: &str,
    size: usize,
) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader, RuntimeError> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = File::open(path).map_err(io(&format!("cannot open `{path}`")))?;
    ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(io("reading Parquet"))?
        .with_batch_size(size)
        .build()
        .map_err(io("reading Parquet"))
}

/// The rows of a Parquet file in batches of at most `size` rows, when given.
#[cfg(feature = "tables")]
fn parquet_batches(
    path: &str,
    size: Option<usize>,
) -> Result<(Arc<Schema>, Vec<RecordBatch>), RuntimeError> {
    use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
    use parquet::file::metadata::ParquetStatisticsPolicy;
    let file = File::open(path).map_err(io(&format!("cannot open `{path}`")))?;
    // Eager reads never prune row groups or columns, so decoding column/size/encoding
    // statistics from the footer is wasted work.
    let options = ArrowReaderOptions::new()
        .with_column_stats_policy(ParquetStatisticsPolicy::SkipAll)
        .with_size_stats_policy(ParquetStatisticsPolicy::SkipAll)
        .with_encoding_stats_policy(ParquetStatisticsPolicy::SkipAll);
    let mut builder = ParquetRecordBatchReaderBuilder::try_new_with_options(file, options)
        .map_err(io("reading Parquet"))?;
    // Eager readers materialise every row anyway: decode the whole file in one batch (up to a
    // 1M-row cap) rather than slicing row groups into 1024-row batches and concatenating them.
    // Bounded batch callers pass `size` explicitly and keep their requested chunk size.
    let batch_size = size.unwrap_or_else(|| {
        let rows = builder.metadata().file_metadata().num_rows() as usize;
        rows.clamp(1, 1 << 20)
    });
    builder = builder.with_batch_size(batch_size);
    let file_schema = builder.schema().clone();
    let batches = builder
        .build()
        .map_err(io("reading Parquet"))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(io("reading Parquet"))?;
    Ok((file_schema, batches))
}

#[cfg(feature = "tables")]
fn read_parquet(path: &str, fields: &[(String, Ty)]) -> Result<RecordBatch, RuntimeError> {
    let (file_schema, mut batches) = parquet_batches(path, None)?;
    let all = match batches.len() {
        1 => batches.pop().expect("one batch"),
        0 => RecordBatch::new_empty(file_schema),
        _ => concat_batches(&file_schema, &batches).map_err(io("reading Parquet"))?,
    };
    conform(&all, fields)
}

#[cfg(feature = "tables")]
fn write_parquet(t: &TableVal, path: &str) -> Result<(), RuntimeError> {
    let file = File::create(path).map_err(io(&format!("cannot create `{path}`")))?;
    let mut w = parquet::arrow::ArrowWriter::try_new(file, t.batch()?.schema(), None)
        .map_err(io("writing Parquet"))?;
    w.write(t.batch()?).map_err(io("writing Parquet"))?;
    w.close().map(|_| ()).map_err(io("writing Parquet"))
}

/// Spark-style `partitionBy` output: writes one `part-0.parquet` per distinct combination of
/// the `partition_by` columns under `<path>/<col>=<value>/...`. With no partition columns,
/// writes a single Parquet file at `path` as before.
#[cfg(feature = "tables")]
fn write_parquet_partitioned(
    t: &TableVal,
    path: &str,
    partition_by: &[String],
) -> Result<(), RuntimeError> {
    if partition_by.is_empty() {
        return write_parquet(t, path);
    }
    let batch = t.batch()?;
    let schema = batch.schema();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(partition_by.len());
    for name in partition_by {
        let idx = schema
            .index_of(name)
            .map_err(|_| RuntimeError::new(format!("write_parquet: no column `{name}`")))?;
        columns.push(batch.column(idx).clone());
    }
    let sanitize = |v: &Value| -> String {
        let s = match v {
            Value::Str(s) => s.to_string(),
            Value::Unit => "__HIVE_DEFAULT_PARTITION__".into(),
            other => format!("{other}"),
        };
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    let mut groups: std::collections::BTreeMap<String, Vec<u32>> =
        std::collections::BTreeMap::new();
    for row in 0..batch.num_rows() {
        let mut key = String::new();
        for (name, col) in partition_by.iter().zip(&columns) {
            let val = cell(col, row)?;
            if !key.is_empty() {
                key.push('/');
            }
            key.push_str(name);
            key.push('=');
            key.push_str(&sanitize(&val));
        }
        groups.entry(key).or_default().push(row as u32);
    }
    std::fs::create_dir_all(path).map_err(io(&format!("cannot create `{path}`")))?;
    for (key, rows) in groups {
        let dir = std::path::Path::new(path).join(&key);
        std::fs::create_dir_all(&dir).map_err(io("creating partition directory"))?;
        let take = arrow::compute::take_record_batch(batch, &arrow::array::UInt32Array::from(rows))
            .map_err(io("slicing partition rows"))?;
        let file = File::create(dir.join("part-0.parquet"))
            .map_err(io("creating partition Parquet file"))?;
        let mut w = parquet::arrow::ArrowWriter::try_new(file, take.schema(), None)
            .map_err(io("writing Parquet"))?;
        w.write(&take).map_err(io("writing Parquet"))?;
        w.close().map(|_| ()).map_err(io("writing Parquet"))?;
    }
    Ok(())
}

/// Runs `query` with the table registered as `t`. DataFusion needs a Tokio runtime, so the
/// query runs on its own short-lived thread and works from any calling context.
#[cfg(feature = "tables")]
fn run_sql(
    batch: &RecordBatch,
    query: &str,
    others: &[&RecordBatch],
) -> Result<RecordBatch, RuntimeError> {
    use datafusion::datasource::MemTable;
    use datafusion::prelude::{SessionConfig, SessionContext};

    // `TELVAX_THREADS` controla o paralelismo de `std.table.sql` (#705). Por padrão usa até
    // 4 núcleos (mesma régua de `local[4]` do harness PySpark); `TELVAX_THREADS=1` força
    // o comportamento single-thread anterior.
    let threads = std::env::var("TELVAX_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, |p| p.get())
                .min(4)
        })
        .max(1);

    let partitions = |b: &RecordBatch| -> Vec<Vec<RecordBatch>> {
        if b.num_rows() == 0 || threads <= 1 {
            return vec![vec![b.clone()]];
        }
        let size = b.num_rows().div_ceil(threads);
        (0..b.num_rows())
            .step_by(size.max(1))
            .map(|off| vec![b.slice(off, size.min(b.num_rows() - off))])
            .collect()
    };

    let outcome = std::thread::scope(|s| {
        s.spawn(|| -> Result<RecordBatch, String> {
            let mut builder = tokio::runtime::Builder::new_multi_thread();
            builder.worker_threads(threads).enable_all();
            let rt = builder.build().map_err(|e| e.to_string())?;
            rt.block_on(async {
                let config = SessionConfig::new().with_target_partitions(threads);
                let ctx = SessionContext::new_with_config(config);
                crate::sql_udf::register(&ctx);
                let provider = MemTable::try_new(batch.schema(), partitions(batch))
                    .map_err(|e| e.to_string())?;
                ctx.register_table("t", Arc::new(provider))
                    .map_err(|e| e.to_string())?;
                // The tables after the first are `u`, `v` and `w`, for joins.
                for (name, other) in ["u", "v", "w"].into_iter().zip(others) {
                    let provider = MemTable::try_new(other.schema(), partitions(other))
                        .map_err(|e| e.to_string())?;
                    ctx.register_table(name, Arc::new(provider))
                        .map_err(|e| e.to_string())?;
                }
                let df = ctx.sql(query).await.map_err(|e| e.to_string())?;
                let schema = Arc::new(df.schema().as_arrow().clone());
                let batches = df.collect().await.map_err(|e| e.to_string())?;
                concat_batches(&schema, &batches).map_err(|e| e.to_string())
            })
        })
        .join()
    });
    match outcome {
        Ok(Ok(b)) => Ok(b),
        Ok(Err(e)) => err(format!("SQL error: {e}")),
        Err(_) => err("the SQL engine panicked"),
    }
}

#[cfg(not(feature = "flight"))]
fn flight_unavailable<T>() -> Result<T, RuntimeError> {
    err("Arrow Flight is not available in this build; build with `--features flight`")
}

#[cfg(not(feature = "tables"))]
fn unavailable<T>(what: &str) -> Result<T, RuntimeError> {
    err(format!(
        "{what} is not available in this build (compiled without the `tables` feature)"
    ))
}

/// The strings of a `List[Text]` argument.
pub(crate) fn want_names(v: &Value) -> Result<Vec<String>, RuntimeError> {
    let Value::Vec(items) = v else {
        return err(format!("expected a List of Text, found {}", v.type_name()));
    };
    items
        .snapshot()
        .iter()
        .map(|x| want_str(x).map(|s| s.to_string()))
        .collect()
}

/// Whether row `i` of a column has no value: it is null, or it is a `NaN` in a float column.
fn is_missing(column: &ArrayRef, i: usize) -> bool {
    if column.is_null(i) {
        return true;
    }
    if let Some(a) = column.as_any().downcast_ref::<Float64Array>() {
        return a.value(i).is_nan();
    }
    if let Some(a) = column.as_any().downcast_ref::<Float32Array>() {
        return a.value(i).is_nan();
    }
    false
}

fn column_of(batch: &RecordBatch, name: &str) -> Result<ArrayRef, RuntimeError> {
    let i = batch.schema().index_of(name).map_err(|_| {
        let names: Vec<_> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        RuntimeError::new(format!(
            "no column `{name}` to group by; the columns are {}",
            names.join(", ")
        ))
    })?;
    Ok(batch.column(i).clone())
}

/// A schema for a batch being assembled: every column starts nullable, and `conform` checks the
/// result type afterwards (so unmatched rows of an outer join become nulls in a `T?` column).
fn staging_schema(fields: &[(String, Ty)]) -> Result<Arc<Schema>, RuntimeError> {
    let cols = fields
        .iter()
        .map(|(n, t)| Ok(Field::new(n, arrow_type(t)?, true)))
        .collect::<Result<Vec<_>, RuntimeError>>()?;
    Ok(Arc::new(Schema::new(cols)))
}

/// A named column, with the name of the operation in the diagnostic.
fn named_column(batch: &RecordBatch, name: &str, op: &str) -> Result<ArrayRef, RuntimeError> {
    let i = batch.schema().index_of(name).map_err(|_| {
        let names: Vec<_> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        RuntimeError::new(format!(
            "`{op}` has no column `{name}`; the columns are {}",
            names.join(", ")
        ))
    })?;
    Ok(batch.column(i).clone())
}

/// A text in a `Utf8` or `LargeUtf8` column, or `None` for a null.
fn text_at(array: &ArrayRef, i: usize) -> Result<Option<&str>, RuntimeError> {
    if array.is_null(i) {
        return Ok(None);
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Ok(Some(a.value(i)));
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Ok(Some(a.value(i)));
    }
    err("expected a Text column")
}

/// The row indices of a join: `(left row, right row)` for each row of the result. A `None` is a
/// row of the other table that had no match, so `take` fills its columns with nulls. Keys are
/// compared as encoded rows, and a null key never matches (as in SQL).
fn join_indices(
    a: &RecordBatch,
    b: &RecordBatch,
    keys: &[String],
    kind: JoinKind,
) -> Result<(UInt32Array, UInt32Array), RuntimeError> {
    let ak = keys
        .iter()
        .map(|k| named_column(a, k, kind.name()))
        .collect::<Result<Vec<_>, _>>()?;
    let bk = keys
        .iter()
        .map(|k| named_column(b, k, kind.name()))
        .collect::<Result<Vec<_>, _>>()?;
    for (x, y) in ak.iter().zip(&bk) {
        if x.data_type() != y.data_type() {
            return err(format!(
                "the key columns have different types: {} and {}",
                x.data_type(),
                y.data_type()
            ));
        }
    }
    let converter = RowConverter::new(
        ak.iter()
            .map(|c| SortField::new(c.data_type().clone()))
            .collect(),
    )
    .map_err(io("joining"))?;
    let arows = converter.convert_columns(&ak).map_err(io("joining"))?;
    let brows = converter.convert_columns(&bk).map_err(io("joining"))?;
    let (mut ai, mut bi) = (Vec::new(), Vec::new());
    match kind {
        JoinKind::Inner | JoinKind::Left => {
            let mut index: HashMap<Vec<u8>, Vec<u32>> = HashMap::new();
            for (j, row) in brows.iter().enumerate() {
                if !bk.iter().any(|c| c.is_null(j)) {
                    index
                        .entry(row.as_ref().to_vec())
                        .or_default()
                        .push(j as u32);
                }
            }
            for (i, row) in arows.iter().enumerate() {
                let found = (!ak.iter().any(|c| c.is_null(i))).then(|| index.get(row.as_ref()));
                match found.flatten() {
                    Some(js) => {
                        for j in js {
                            ai.push(Some(i as u32));
                            bi.push(Some(*j));
                        }
                    }
                    None if kind == JoinKind::Left => {
                        ai.push(Some(i as u32));
                        bi.push(None);
                    }
                    None => {}
                }
            }
        }
        JoinKind::Right => {
            let mut index: HashMap<Vec<u8>, Vec<u32>> = HashMap::new();
            for (i, row) in arows.iter().enumerate() {
                if !ak.iter().any(|c| c.is_null(i)) {
                    index
                        .entry(row.as_ref().to_vec())
                        .or_default()
                        .push(i as u32);
                }
            }
            for (j, row) in brows.iter().enumerate() {
                let found = (!bk.iter().any(|c| c.is_null(j))).then(|| index.get(row.as_ref()));
                match found.flatten() {
                    Some(is) => {
                        for i in is {
                            ai.push(Some(*i));
                            bi.push(Some(j as u32));
                        }
                    }
                    None => {
                        ai.push(None);
                        bi.push(Some(j as u32));
                    }
                }
            }
        }
    }
    Ok((UInt32Array::from(ai), UInt32Array::from(bi)))
}

/// The columns of `t.pivot(index, category, values, categories)`, in the order of the result
/// fields: the index, then one column per (category, value) pair. A pair with no row is null.
fn pivot_columns(
    batch: &RecordBatch,
    index: &str,
    category: &str,
    values: &[String],
    categories: &[String],
) -> Result<Vec<ArrayRef>, RuntimeError> {
    let idx = named_column(batch, index, "pivot")?;
    let cat = named_column(batch, category, "pivot")?;
    let converter =
        RowConverter::new(vec![SortField::new(idx.data_type().clone())]).map_err(io("pivoting"))?;
    let rows = converter
        .convert_columns(std::slice::from_ref(&idx))
        .map_err(io("pivoting"))?;
    let mut groups: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut firsts: Vec<u32> = Vec::new();
    // The result has one row per index value and one cell per output column (category, value).
    // `positions` records which input row supplies each cell; an unrecorded cell is null.
    let ncols = categories.len() * values.len();
    let mut positions: Vec<(usize, usize, u32)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if idx.is_null(i) || cat.is_null(i) {
            return err("`pivot` needs a value in the index and the category column of every row");
        }
        let next = groups.len();
        let g = *groups.entry(row.as_ref().to_vec()).or_insert_with(|| {
            firsts.push(i as u32);
            next
        });
        let Some(c) = text_at(&cat, i)? else {
            return err("`pivot` needs a Text value in the category column of every row");
        };
        let Some(at) = categories.iter().position(|x| x == c) else {
            return err(format!(
                "`pivot` has no category `{c}`; the categories are {}",
                categories.join(", ")
            ));
        };
        for (v, _) in values.iter().enumerate() {
            positions.push((at * values.len() + v, g, i as u32));
        }
    }
    let mut cells: Vec<Vec<Option<u32>>> = (0..ncols).map(|_| vec![None; groups.len()]).collect();
    for (col, g, i) in positions {
        if cells[col][g].is_some() {
            return err(
                "`pivot` has two rows for the same index value and category; aggregate first with `group_by`",
            );
        }
        cells[col][g] = Some(i);
    }
    let mut cols = vec![take(&idx, &UInt32Array::from(firsts), None).map_err(io("pivoting"))?];
    for (col, cell) in cells.into_iter().enumerate() {
        let value = &values[col % values.len()];
        cols.push(
            take(
                &named_column(batch, value, "pivot")?,
                &UInt32Array::from(cell),
                None,
            )
            .map_err(io("pivoting"))?,
        );
    }
    Ok(cols)
}

/// The columns of `t.melt(ids, values, variable, value_name)`: the id columns, the name of the
/// source value column, and the values, one output row per input row and value column.
fn melt_columns(
    batch: &RecordBatch,
    ids: &[String],
    values: &[String],
) -> Result<Vec<ArrayRef>, RuntimeError> {
    let rows = batch.num_rows();
    let all = UInt32Array::from(
        (0..values.len())
            .flat_map(|_| (0..rows as u32).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
    );
    let one = UInt32Array::from((0..rows as u32).collect::<Vec<_>>());
    let mut cols = Vec::new();
    for id in ids {
        cols.push(take(&named_column(batch, id, "melt")?, &all, None).map_err(io("melting"))?);
    }
    let mut labels = Vec::with_capacity(rows * values.len());
    for value in values {
        for _ in 0..rows {
            labels.push(value.as_str());
        }
    }
    cols.push(Arc::new(StringArray::from(labels)));
    let mut parts = Vec::new();
    for value in values {
        parts.push(take(&named_column(batch, value, "melt")?, &one, None).map_err(io("melting"))?);
    }
    let refs: Vec<&dyn Array> = parts.iter().map(|a| a.as_ref()).collect();
    cols.push(concat(&refs).map_err(io("melting"))?);
    Ok(cols)
}

/// `group_by`: one row per distinct key, in order of first appearance, then the aggregations
/// (`column:function`) as columns named `<column>_<function>`. Sums and means of the same group
/// are added in row order.
fn group_by(
    batch: &RecordBatch,
    keys: &[String],
    aggs: &[String],
) -> Result<RecordBatch, RuntimeError> {
    let key_cols: Vec<ArrayRef> = keys
        .iter()
        .map(|k| column_of(batch, k))
        .collect::<Result<_, _>>()?;
    let converter = RowConverter::new(
        key_cols
            .iter()
            .map(|c| SortField::new(c.data_type().clone()))
            .collect(),
    )
    .map_err(io("grouping"))?;
    let rows = converter
        .convert_columns(&key_cols)
        .map_err(io("grouping"))?;
    let mut ids: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut group_of = Vec::with_capacity(batch.num_rows());
    let mut firsts: Vec<u32> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let next = ids.len();
        let g = *ids.entry(row.as_ref().to_vec()).or_insert_with(|| {
            firsts.push(i as u32);
            next
        });
        group_of.push(g);
    }
    let groups = firsts.len();
    let first = UInt32Array::from(firsts);
    let mut out: Vec<(String, ArrayRef)> = Vec::new();
    for (name, col) in keys.iter().zip(&key_cols) {
        out.push((
            name.clone(),
            take(col, &first, None).map_err(io("grouping"))?,
        ));
    }
    for spec in aggs {
        let Some((column, func)) = spec.split_once(':') else {
            return err(format!(
                "write the aggregation as `column:function`, found `{spec}`"
            ));
        };
        let col = column_of(batch, column)?;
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
                    let v = cast(&col, &DataType::Float64).map_err(io("grouping"))?;
                    let v = v.as_any().downcast_ref::<Float64Array>().unwrap();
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
                    let v = cast(&col, &DataType::Int64).map_err(io("grouping"))?;
                    let v = v.as_any().downcast_ref::<Int64Array>().unwrap();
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
            other => return err(format!("unknown aggregation `{other}`")),
        };
        out.push((format!("{column}_{func}"), array));
    }
    RecordBatch::try_from_iter(out).map_err(io("grouping"))
}

// ---- Time-series operations ---------------------------------------------------------------

/// The instant of a `Date` or `Timestamp` cell, in microseconds since 1970; `None` for a null.
fn time_key(field: &Field, col: &ArrayRef, i: usize) -> Result<Option<i64>, RuntimeError> {
    if col.is_null(i) {
        return Ok(None);
    }
    let text = match cell(col, i)? {
        Value::Str(s) => s,
        other => {
            return err(format!(
                "expected a Date or Timestamp, found {}",
                other.type_name()
            ));
        }
    };
    match field.data_type() {
        DataType::Date32 | DataType::Date64 => {
            Ok(Some(i64::from(parse_date(&text)?) * 86_400_000_000))
        }
        DataType::Timestamp(..) => Ok(Some(parse_timestamp(&text)?)),
        other => err(format!("`{other}` is not a time column")),
    }
}

/// The time keys of every row in row order, and an error if the table is not sorted by them.
fn sorted_keys(
    field: &Field,
    col: &ArrayRef,
    rows: usize,
    what: &str,
    name: &str,
) -> Result<Vec<i64>, RuntimeError> {
    let mut keys = Vec::with_capacity(rows);
    for i in 0..rows {
        match time_key(field, col, i)? {
            Some(k) => keys.push(k),
            None => {
                return err(format!(
                    "`{what}`: row {i} has no `{name}`, so there is no time to window by"
                ));
            }
        }
    }
    if keys.windows(2).any(|w| w[0] > w[1]) {
        return err(format!(
            "`{what}` needs the table sorted by `{name}`; call `sort_by(\"{name}\")` first"
        ));
    }
    Ok(keys)
}

/// Applies a window reducer to one window of rows.
fn reduce(interp: &Interp, f: &Value, rows: Vec<Value>) -> Result<Value, RuntimeError> {
    interp.apply(f, vec![Value::vec(rows)])
}

/// A reducer's value in the form the inferred result column needs: a `V?` column gets `Some(v)`.
fn as_column_value(v: Value, ty: &Ty) -> Value {
    if matches!(ty, Ty::Option(_)) && !matches!(&v, Value::Enum(e) if e.name == "Option") {
        Value::some(v)
    } else {
        v
    }
}

/// A table with one column replaced by `cells`, in the shape of the inferred result schema.
fn with_cells(
    t: &TableVal,
    schema: String,
    fields: &[(String, Ty)],
    name: &str,
    cells: &[Value],
) -> Res {
    let ty = fields
        .iter()
        .find(|(n, _)| n.as_str() == name)
        .map(|(_, t)| t)
        .ok_or_else(|| RuntimeError::new(format!("no column `{name}` in the result")))?;
    let array = build_column(ty, cells)?;
    let mut columns = Vec::with_capacity(fields.len());
    for (field, _) in fields {
        if field.as_str() == name {
            columns.push(array.clone());
        } else {
            let i = t
                .batch()?
                .schema()
                .index_of(field)
                .map_err(|_| RuntimeError::new(format!("the table has no column `{field}`")))?;
            columns.push(t.batch()?.column(i).clone());
        }
    }
    let batch =
        RecordBatch::try_new(schema_of(fields)?, columns).map_err(io("building the table"))?;
    table(schema, batch)
}

/// The field and array of a named column.
fn field_column(t: &TableVal, name: &str) -> Result<(Field, ArrayRef), RuntimeError> {
    let schema = t.batch()?.schema();
    let i = schema.index_of(name).map_err(|_| {
        let names: Vec<_> = schema.fields().iter().map(|f| f.name().clone()).collect();
        RuntimeError::new(format!(
            "no column `{name}`; the columns are {}",
            names.join(", ")
        ))
    })?;
    Ok((schema.field(i).clone(), t.batch()?.column(i).clone()))
}

fn whole(v: Value, nullable: bool) -> Value {
    if nullable && !matches!(&v, Value::Enum(e) if e.name == "Option") {
        Value::some(v)
    } else {
        v
    }
}

fn floor_div(a: i64, b: i64) -> i64 {
    let q = a / b;
    if a < 0 && a % b != 0 { q - 1 } else { q }
}

/// A bucket of a `resample` interval.
#[derive(Clone, Copy, Debug)]
enum Unit {
    Second,
    Minute,
    Hour,
    Day,
    Week,
    Month,
}

struct Interval {
    n: i64,
    unit: Unit,
}

fn parse_interval(s: &str) -> Result<Interval, RuntimeError> {
    let at = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (num, unit) = s.split_at(at);
    let n: i64 = num
        .parse()
        .map_err(|_| RuntimeError::new(format!("`{s}` is not an interval; write e.g. `7d`")))?;
    if n < 1 {
        return err("a resample interval must be at least one unit");
    }
    let unit = if unit == "M" {
        Unit::Month
    } else {
        match unit.to_ascii_lowercase().as_str() {
            "s" | "sec" | "secs" | "second" | "seconds" => Unit::Second,
            "m" | "min" | "mins" | "minute" | "minutes" => Unit::Minute,
            "h" | "hour" | "hours" => Unit::Hour,
            "d" | "day" | "days" => Unit::Day,
            "w" | "week" | "weeks" => Unit::Week,
            "mo" | "month" | "months" => Unit::Month,
            other => {
                return err(format!(
                    "unknown interval unit `{other}`; use s, m, h, d, w or mo"
                ));
            }
        }
    };
    Ok(Interval { n, unit })
}

/// The instant of a wall-clock time in a zone. An ambiguous time takes the first occurrence; a
/// nonexistent one is an error, the same rule as `std.time.from_local` and `add_days_in_zone`.
fn local_to_instant(naive: chrono::NaiveDateTime, tz: chrono_tz::Tz) -> Result<i64, RuntimeError> {
    use chrono::LocalResult;
    Ok(match tz.from_local_datetime(&naive) {
        LocalResult::Single(dt) => dt,
        LocalResult::Ambiguous(first, _) => first,
        LocalResult::None => {
            return err(format!(
                "{} does not exist in this time zone (the clocks go forward there)",
                naive.format("%Y-%m-%dT%H:%M:%S")
            ));
        }
    }
    .timestamp_micros())
}

/// The bucket id and the text of its start for one time. `zone` makes the buckets follow local
/// wall time, so a day over a DST change is 23 or 25 hours long.
fn bucket(
    micros: i64,
    iv: &Interval,
    zone: Option<chrono_tz::Tz>,
    date_column: bool,
) -> Result<(String, String), RuntimeError> {
    const DAY: i64 = 86_400_000_000;
    let moment = chrono::DateTime::from_timestamp_micros(micros)
        .ok_or_else(|| RuntimeError::new("a time is out of range"))?;
    let wall = match zone {
        Some(tz) => moment
            .with_timezone(&tz)
            .naive_local()
            .and_utc()
            .timestamp_micros(),
        None => micros,
    };
    let (q, start) = match iv.unit {
        Unit::Second | Unit::Minute | Unit::Hour => {
            let per = match iv.unit {
                Unit::Second => 1_000_000,
                Unit::Minute => 60 * 1_000_000,
                _ => 3600 * 1_000_000,
            };
            let step = iv.n * per;
            let q = floor_div(wall, step);
            (q, q * step)
        }
        Unit::Day | Unit::Week => {
            let step = iv.n * if matches!(iv.unit, Unit::Week) { 7 } else { 1 } * DAY;
            let q = floor_div(wall, step);
            (q, q * step)
        }
        Unit::Month => {
            let w = chrono::DateTime::from_timestamp_micros(wall)
                .ok_or_else(|| RuntimeError::new("a time is out of range"))?;
            let index = i64::from(w.year()) * 12 + i64::from(w.month()) - 1;
            let epoch = 1970 * 12;
            let q = floor_div(index - epoch, iv.n);
            let start = epoch + q * iv.n;
            let date =
                chrono::NaiveDate::from_ymd_opt((start / 12) as i32, (start % 12) as u32 + 1, 1)
                    .ok_or_else(|| RuntimeError::new("a month bucket is out of range"))?;
            (
                q,
                date.and_hms_opt(0, 0, 0)
                    .unwrap()
                    .and_utc()
                    .timestamp_micros(),
            )
        }
    };
    let key = format!("{:?}:{}", iv.unit, q);
    let text = if date_column {
        let d = chrono::DateTime::from_timestamp_micros(start)
            .ok_or_else(|| RuntimeError::new("a time is out of range"))?
            .naive_utc()
            .date();
        d.format("%Y-%m-%d").to_string()
    } else {
        let start = if let Some(tz) = zone {
            let naive = chrono::DateTime::from_timestamp_micros(start)
                .ok_or_else(|| RuntimeError::new("a time is out of range"))?
                .naive_utc();
            local_to_instant(naive, tz)?
        } else {
            start
        };
        chrono::DateTime::from_timestamp_micros(start)
            .ok_or_else(|| RuntimeError::new("a time is out of range"))?
            .to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true)
    };
    Ok((key, text))
}

fn rolling(
    interp: &Interp,
    t: &TableVal,
    schema: String,
    fields: &[(String, Ty)],
    name: &str,
    n: i64,
    f: &Value,
) -> Res {
    if n < 1 {
        return err("`rolling` needs a window of at least one row");
    }
    let n = n as usize;
    let ty = &fields
        .iter()
        .find(|(f, _)| f.as_str() == name)
        .map(|(_, t)| t)
        .cloned()
        .unwrap_or(Ty::Unknown);
    let mut cells = Vec::with_capacity(t.rows());
    for i in 0..t.rows() {
        if i + 1 < n {
            cells.push(Value::none());
            continue;
        }
        let rows = (i + 1 - n..=i)
            .map(|j| t.row(j))
            .collect::<Result<Vec<_>, _>>()?;
        cells.push(as_column_value(reduce(interp, f, rows)?, ty));
    }
    with_cells(t, schema, fields, name, &cells)
}

#[allow(clippy::too_many_arguments)]
fn rolling_by(
    interp: &Interp,
    t: &TableVal,
    schema: String,
    fields: &[(String, Ty)],
    name: &str,
    time: &str,
    seconds: f64,
    f: &Value,
) -> Res {
    let (field, col) = field_column(t, time)?;
    let keys = sorted_keys(&field, &col, t.rows(), "rolling_by", time)?;
    if !seconds.is_finite() || seconds < 0.0 {
        return err("`rolling_by` needs a duration of zero or more seconds");
    }
    let span = (seconds * 1_000_000.0).round() as i64;
    let ty = &fields
        .iter()
        .find(|(f, _)| f.as_str() == name)
        .map(|(_, t)| t)
        .cloned()
        .unwrap_or(Ty::Unknown);
    let mut cells = Vec::with_capacity(t.rows());
    for i in 0..t.rows() {
        let start = (0..=i)
            .rev()
            .find(|&j| keys[i] - keys[j] >= span)
            .map_or(0, |j| j + 1);
        let rows = (start..=i)
            .map(|j| t.row(j))
            .collect::<Result<Vec<_>, _>>()?;
        cells.push(as_column_value(reduce(interp, f, rows)?, ty));
    }
    with_cells(t, schema, fields, name, &cells)
}

#[allow(clippy::too_many_arguments)]
fn resample(
    interp: &Interp,
    t: &TableVal,
    schema: String,
    fields: &[(String, Ty)],
    time: &str,
    interval: &str,
    name: &str,
    zone: Option<&str>,
    f: &Value,
) -> Res {
    let (field, col) = field_column(t, time)?;
    if !matches!(
        field.data_type(),
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(..)
    ) {
        return err(format!(
            "`resample` needs `{time}` to be a Date or a Timestamp"
        ));
    }
    let keys = sorted_keys(&field, &col, t.rows(), "resample", time)?;
    let iv = parse_interval(interval)?;
    let tz = zone
        .map(|z| {
            z.parse::<chrono_tz::Tz>().map_err(|_| {
                RuntimeError::new(format!(
                    "`{z}` is not an IANA time zone (try `America/New_York`)"
                ))
            })
        })
        .transpose()?;
    let date_column = matches!(field.data_type(), DataType::Date32 | DataType::Date64);
    let mut ids: HashMap<String, usize> = HashMap::new();
    let mut starts: Vec<String> = Vec::new();
    let mut groups: Vec<Vec<Value>> = Vec::new();
    for (i, key_value) in keys.iter().enumerate() {
        let (key, start) = bucket(*key_value, &iv, tz, date_column)?;
        let at = match ids.get(&key) {
            Some(&at) => at,
            None => {
                let at = starts.len();
                ids.insert(key, at);
                starts.push(start);
                groups.push(Vec::new());
                at
            }
        };
        groups[at].push(t.row(i)?);
    }
    let (mut time_cells, mut value_cells) = (Vec::new(), Vec::new());
    for (rows, start) in groups.into_iter().zip(starts) {
        time_cells.push(Value::str(start));
        value_cells.push(reduce(interp, f, rows)?);
    }
    let mut columns = Vec::with_capacity(fields.len());
    for (field_name, ty) in fields {
        let cells = if field_name.as_str() == time {
            &time_cells
        } else if field_name.as_str() == name {
            &value_cells
        } else {
            return err(format!(
                "`resample` has no column `{field_name}` in its result"
            ));
        };
        columns.push(build_column(ty, cells)?);
    }
    let batch = RecordBatch::try_new(schema_of(fields)?, columns).map_err(io("resampling"))?;
    table(schema, batch)
}

#[derive(Clone, Copy)]
enum Num {
    Int(i64),
    Float(f64),
}

fn num(v: Value) -> Result<Option<Num>, RuntimeError> {
    let v = match v {
        Value::Enum(e) if e.name == "Option" => match e.fields.first().cloned() {
            Some(v) => v,
            None => return Ok(None),
        },
        other => other,
    };
    Ok(Some(match v {
        Value::Int(i) => Num::Int(i),
        Value::Float(x) => Num::Float(x),
        other => return err(format!("expected a number, found {}", other.type_name())),
    }))
}

fn num_f64(n: Num) -> f64 {
    match n {
        Num::Int(i) => i as f64,
        Num::Float(x) => x,
    }
}

fn source(
    t: &TableVal,
    field: &Field,
    col: &ArrayRef,
    r: usize,
    n: i64,
    what: &str,
) -> Result<Option<Value>, RuntimeError> {
    let at = r as i64 - n;
    if at < 0 || at >= t.rows() as i64 {
        if field.is_nullable() {
            Ok(Some(Value::none()))
        } else {
            err(format!(
                "`{what}` leaves empty cells; declare the column as `V?` so it can hold nulls"
            ))
        }
    } else {
        Ok(Some(field_cell(field, col, at as usize)?))
    }
}

fn shift(t: &TableVal, schema: String, fields: &[(String, Ty)], name: &str, n: i64) -> Res {
    let (field, col) = field_column(t, name)?;
    let mut cells = Vec::with_capacity(t.rows());
    for r in 0..t.rows() {
        cells.push(source(t, &field, &col, r, n, "shift")?.unwrap());
    }
    with_cells(t, schema, fields, name, &cells)
}

fn diff(t: &TableVal, schema: String, fields: &[(String, Ty)], name: &str, n: i64) -> Res {
    let (field, col) = field_column(t, name)?;
    let mut cells = Vec::with_capacity(t.rows());
    for r in 0..t.rows() {
        let current = field_cell(&field, &col, r)?;
        let previous = source(t, &field, &col, r, n, "diff")?.unwrap();
        let value = match (num(current)?, num(previous)?) {
            (Some(a), Some(b)) => match (a, b) {
                (Num::Int(x), Num::Int(y)) => Value::Int(x.checked_sub(y).ok_or_else(|| {
                    RuntimeError::new("`diff`: the result does not fit in an Int")
                })?),
                (a, b) => Value::Float(num_f64(a) - num_f64(b)),
            },
            _ => Value::none(),
        };
        if !field.is_nullable() && matches!(&value, Value::Enum(e) if e.name == "Option") {
            return err(
                "`diff` leaves empty cells; declare the column as `V?` so it can hold nulls",
            );
        }
        cells.push(whole(value, field.is_nullable()));
    }
    with_cells(t, schema, fields, name, &cells)
}

fn cum_sum(t: &TableVal, schema: String, fields: &[(String, Ty)], name: &str) -> Res {
    let (field, col) = field_column(t, name)?;
    let mut acc: Option<Num> = None;
    let mut cells = Vec::with_capacity(t.rows());
    for r in 0..t.rows() {
        let Some(v) = num(field_cell(&field, &col, r)?)? else {
            if !field.is_nullable() {
                return err("`cum_sum` found a null in a column that cannot hold nulls");
            }
            cells.push(Value::none());
            continue;
        };
        acc = Some(match (acc, v) {
            (None, v) => v,
            (Some(Num::Int(a)), Num::Int(b)) => Num::Int(a.checked_add(b).ok_or_else(|| {
                RuntimeError::new("`cum_sum`: the running total does not fit in an Int")
            })?),
            (Some(a), b) => Num::Float(num_f64(a) + num_f64(b)),
        });
        let value = match acc.unwrap() {
            Num::Int(i) => Value::Int(i),
            Num::Float(x) => Value::Float(x),
        };
        cells.push(whole(value, field.is_nullable()));
    }
    with_cells(t, schema, fields, name, &cells)
}

fn rank(t: &TableVal, schema: String, fields: &[(String, Ty)], name: &str) -> Res {
    let (field, col) = field_column(t, name)?;
    let mut keys: Vec<Option<Num>> = Vec::with_capacity(t.rows());
    for r in 0..t.rows() {
        keys.push(num(field_cell(&field, &col, r)?)?);
    }
    let mut sorted: Vec<Num> = keys.iter().flatten().copied().collect();
    sorted.sort_by(|a, b| num_f64(*a).total_cmp(&num_f64(*b)));
    let mut cells = Vec::with_capacity(t.rows());
    for key in &keys {
        let Some(key) = key else {
            if !field.is_nullable() {
                return err("`rank` found a null in a column that cannot hold nulls");
            }
            cells.push(Value::none());
            continue;
        };
        let place = sorted
            .iter()
            .position(|x| num_f64(*x) == num_f64(*key))
            .unwrap()
            + 1;
        cells.push(whole(Value::Int(place as i64), field.is_nullable()));
    }
    with_cells(t, schema, fields, name, &cells)
}

/// Open a lazy CSV or Parquet source. Only the header/schema is inspected; no data batch is
/// decoded until a forcing point reads from the value.
fn lazy_open(interp: &Interp, name: &str, args: &[Value], result: &Ty) -> Res {
    let schema = schema_name(result, name)?;
    let fields = fields_of(interp, &schema)?.to_vec();
    let file = want_str(&args[0])?;
    let batch_rows = chunk_size(&args[1])?;
    let source = if name == "lazy_csv" {
        csv_spec(&file, &fields)?;
        LazySource::Csv(file.to_string())
    } else {
        #[cfg(feature = "tables")]
        {
            use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
            let f = File::open(file.as_ref()).map_err(io(&format!("cannot open `{file}`")))?;
            let b = ParquetRecordBatchReaderBuilder::try_new(f).map_err(io("reading Parquet"))?;
            for (n, _) in &fields {
                if b.schema().index_of(n).is_err() {
                    return err(format!("the file `{file}` has no column `{n}`"));
                }
            }
            LazySource::Parquet(file.to_string())
        }
        #[cfg(not(feature = "tables"))]
        {
            let _ = file;
            return unavailable("Parquet");
        }
    };
    Ok(Value::LazyTable(Arc::new(LazyTableVal {
        schema,
        fields,
        source,
        batch_rows,
        transforms: Vec::new(),
        rows: Arc::new(std::sync::Mutex::new(None)),
        count: Arc::new(std::sync::Mutex::new(None)),
    })))
}

/// A typed column reduction. `sum` returns the field's integer or float type; `mean` always a
/// float. Nulls are skipped, and an empty or all-null nullable column gives `None`, as the
/// interpreter's `group_by` reduction does.
fn reduce_scalar(interp: &Interp, name: &str, args: &[Value], result: &Ty) -> Res {
    let t = want_table(interp, &args[0])?;
    let column = want_str(&args[1])?;
    let names: Vec<_> = t
        .batch()?
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let idx = t.batch()?.schema().index_of(&column).map_err(|_| {
        RuntimeError::new(format!(
            "`{name}` has no column `{column}`; the columns are {}",
            names.join(", ")
        ))
    })?;
    let field = t.batch()?.schema().field(idx).clone();
    let col = t.batch()?.column(idx).clone();
    let nullable = field.is_nullable();
    let dt = col.data_type().clone();
    if !matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
    ) {
        return err(format!(
            "`{name}` needs a numeric column, found `{column}` of type `{dt}`"
        ));
    }
    let is_mean = name == "mean";
    let wrap = |v: Value| {
        if matches!(result, Ty::Option(_)) {
            Value::some(v)
        } else {
            v
        }
    };
    let none = || {
        if matches!(result, Ty::Option(_)) {
            Value::none()
        } else if is_mean {
            Value::Float(0.0)
        } else {
            Value::Int(0)
        }
    };
    if is_mean || matches!(dt, DataType::Float32 | DataType::Float64) {
        // Fast path for the common f64 column: `pairwise_sum` consumes the Arrow buffer
        // directly, keeping the RFC 0050 block order without casting or allocating.
        if let Some(v) = col.as_any().downcast_ref::<Float64Array>() {
            let n = v.len() - v.null_count();
            if n == 0 {
                return Ok(none());
            }
            let total = if v.null_count() == 0 {
                crate::accum::pairwise_sum(v.values())
            } else {
                let xs: Vec<f64> = v.iter().flatten().collect();
                crate::accum::pairwise_sum(&xs)
            };
            let value = if is_mean { total / n as f64 } else { total };
            return Ok(wrap(Value::Float(value)));
        }
        let casted = cast(&col, &DataType::Float64).map_err(io("reducing"))?;
        let v = casted.as_any().downcast_ref::<Float64Array>().expect("f64");
        let xs: Vec<f64> = v.iter().flatten().collect();
        let n = xs.len();
        if n == 0 {
            return Ok(none());
        }
        let total = crate::accum::pairwise_sum(&xs);
        let value = if is_mean { total / n as f64 } else { total };
        Ok(wrap(Value::Float(value)))
    } else {
        let casted = cast(&col, &DataType::Int64).map_err(io("reducing"))?;
        let v = casted.as_any().downcast_ref::<Int64Array>().expect("i64");
        let (mut total, mut n) = (0i128, 0usize);
        for x in v.iter().flatten() {
            total += i128::from(x);
            n += 1;
        }
        if n == 0 {
            return Ok(none());
        }
        let out = i64::try_from(total).map_err(|_| {
            RuntimeError::new(format!("the sum of `{column}` does not fit in an Int"))
        })?;
        let _ = nullable;
        Ok(wrap(Value::Int(out)))
    }
}

/// `std.table.explode(t, column)` / `explode_outer`: expands one row per element of a
/// `List[T]` column, repeating all other columns. Without `outer`, empty and null lists emit
/// no row; with `outer`, they emit one row with `None` in the exploded column.
fn explode_call(args: &[Value], outer: bool) -> Res {
    if args.len() != 2 {
        return err("std.table.explode: expected a table and a column name");
    }
    let Value::Table(t) = &args[0] else {
        return err(format!(
            "std.table.explode: expected a Table, found {}",
            args[0].type_name()
        ));
    };
    let Value::Str(col) = &args[1] else {
        return err("std.table.explode: column must be Text");
    };
    let batch = t.batch()?;
    let idx = batch
        .schema()
        .index_of(col.as_ref())
        .map_err(|_| RuntimeError::new(format!("std.table.explode: no column `{col}`")))?;
    use arrow::array::{Array, ArrayRef, ListArray};
    let Some(list) = batch.column(idx).as_any().downcast_ref::<ListArray>() else {
        return err("std.table.explode: column must be a List");
    };
    let offsets = list.value_offsets();
    let mut picks: Vec<(usize, Option<usize>)> = Vec::new();
    for row in 0..batch.num_rows() {
        if list.is_null(row) {
            if outer {
                picks.push((row, None));
            }
            continue;
        }
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        if end == start {
            if outer {
                picks.push((row, None));
            }
        } else {
            for k in start..end {
                picks.push((row, Some(k)));
            }
        }
    }
    let values = list.values().clone();
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(batch.num_columns());
    for (ci, arr) in batch.columns().iter().enumerate() {
        let refs: Vec<ArrayRef> = if ci == idx {
            picks
                .iter()
                .map(|&(_, item)| match item {
                    Some(k) => values.slice(k, 1),
                    None => arrow::array::new_null_array(values.data_type(), 1),
                })
                .collect()
        } else {
            picks.iter().map(|&(row, _)| arr.slice(row, 1)).collect()
        };
        let combined = if refs.is_empty() {
            arrow::array::new_null_array(arr.data_type(), 0)
        } else {
            let slices: Vec<&dyn Array> = refs.iter().map(|a| a.as_ref()).collect();
            arrow::compute::concat(&slices)
                .map_err(|e| RuntimeError::new(format!("std.table.explode: {e}")))?
        };
        cols.push(combined);
    }
    let item_type = list.value_type().clone();
    let fields = batch
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            if i == idx {
                Arc::new(arrow::datatypes::Field::new(
                    f.name(),
                    item_type.clone(),
                    true,
                ))
            } else {
                f.clone()
            }
        })
        .collect::<Vec<_>>();
    let out = RecordBatch::try_new(Arc::new(arrow::datatypes::Schema::new(fields)), cols)
        .map_err(|e| RuntimeError::new(format!("std.table.explode: {e}")))?;
    Ok(Value::Table(Arc::new(TableVal::new(t.schema.clone(), out))))
}

pub(crate) fn call(interp: &Interp, path: &str, args: &[Value], result: &Ty) -> Res {
    let name = path.rsplit("::").next().unwrap_or(path);
    match name {
        "lazy_csv" | "lazy_parquet" => lazy_open(interp, name, args, result),
        "collect" => Ok(Value::Table(want_table(interp, &args[0])?)),
        "sum" | "mean" => reduce_scalar(interp, name, args, result),
        "describe" => {
            let t = match &args[0] {
                Value::Frame(t) => t.clone(),
                Value::Table(_) | Value::LazyTable(_) => want_table(interp, &args[0])?,
                other => return err(format!("expected a Table, found {}", other.type_name())),
            };
            Ok(Value::Frame(t))
        }
        "len" => match &args[0] {
            Value::LazyTable(t) => Ok(Value::Int(lazy_len(interp, t)? as i64)),
            _ => Ok(Value::Int(want_table(interp, &args[0])?.rows() as i64)),
        },
        "read_csv" | "read_parquet" | "read_ipc" | "read_json" => {
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            let file = want_str(&args[0])?;
            if name == "read_csv" {
                // Validate the header and every declared column up front with the same
                // column decoder used at access time, then keep the source so subsequent
                // accesses reuse the cached arrays instead of materialising a joined batch.
                let _ = csv_spec(&file, fields)?;
                let t =
                    crate::value::TableVal::from_csv(schema, Arc::from(&*file), fields.to_vec());
                for (col, _) in fields {
                    if let Some(Err(e)) = t.csv_column(col) {
                        return Err(e);
                    }
                }
                return Ok(Value::Table(Arc::new(t)));
            }
            let batch = if name == "read_json" {
                #[cfg(feature = "tables")]
                {
                    let multiline = match args.get(1) {
                        Some(Value::Bool(b)) => *b,
                        None => false,
                        Some(_) => return err("std.table.read_json: multiline must be a Bool"),
                    };
                    read_json(&file, fields, multiline)?
                }
                #[cfg(not(feature = "tables"))]
                {
                    return unavailable("JSON");
                }
            } else if name == "read_ipc" {
                read_ipc(&file, fields)?
            } else {
                #[cfg(feature = "tables")]
                {
                    read_parquet(&file, fields)?
                }
                #[cfg(not(feature = "tables"))]
                {
                    return unavailable("Parquet");
                }
            };
            Ok(Value::Table(Arc::new(crate::value::TableVal::new(
                schema, batch,
            ))))
        }
        "read_csv_batches" | "read_parquet_batches" | "read_ipc_batches" => {
            let Ty::Vec(row) = result else {
                return err(format!("`{path}` needs a statically known result type"));
            };
            let schema = schema_name(row, path)?;
            let fields = fields_of(interp, &schema)?;
            let file = want_str(&args[0])?;
            let size = chunk_size(&args[1])?;
            let batches: Vec<RecordBatch> = match name {
                "read_csv_batches" => csv_batches(&file, fields, size)?.1,
                "read_ipc_batches" => ipc_batches(&file)?
                    .1
                    .iter()
                    .flat_map(|b| slices(b, size))
                    .collect(),
                _ => {
                    #[cfg(feature = "tables")]
                    {
                        parquet_batches(&file, Some(size))?.1
                    }
                    #[cfg(not(feature = "tables"))]
                    {
                        return unavailable("Parquet");
                    }
                }
            };
            Ok(Value::vec(
                batches
                    .iter()
                    .filter(|b| b.num_rows() > 0)
                    .map(|b| table(schema.clone(), conform(b, fields)?))
                    .collect::<Result<_, _>>()?,
            ))
        }
        "split" => {
            let t = want_table(interp, &args[0])?;
            let size = chunk_size(&args[1])?;
            Ok(Value::vec(
                slices(t.batch()?, size)
                    .into_iter()
                    .map(|b| table(t.schema.clone(), b))
                    .collect::<Result<_, _>>()?,
            ))
        }
        "read_flight" => {
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            let (url, ticket) = (want_str(&args[0])?, want_str(&args[1])?);
            #[cfg(feature = "flight")]
            {
                let batches = crate::flight::read(&url, &ticket)?;
                let Some(first) = batches.first() else {
                    return err(format!("the Flight server returned no data for `{ticket}`"));
                };
                let all =
                    concat_batches(&first.schema(), &batches).map_err(io("reading Flight"))?;
                table(schema, conform(&all, fields)?)
            }
            #[cfg(not(feature = "flight"))]
            {
                let _ = (fields, url, ticket);
                flight_unavailable()
            }
        }
        "write_flight" => {
            let t = want_table(interp, &args[0])?;
            let (url, name) = (want_str(&args[1])?, want_str(&args[2])?);
            #[cfg(feature = "flight")]
            {
                crate::flight::write(&url, &name, t.batch()?).map(|()| Value::Unit)
            }
            #[cfg(not(feature = "flight"))]
            {
                let _ = (t, url, name);
                flight_unavailable()
            }
        }
        "write_ipc" => {
            write_ipc(&*want_table(interp, &args[0])?, &want_str(&args[1])?).map(|()| Value::Unit)
        }
        "write_csv" => {
            write_csv(&*want_table(interp, &args[0])?, &want_str(&args[1])?).map(|()| Value::Unit)
        }
        "write_parquet" => {
            #[cfg(feature = "tables")]
            {
                let t = want_table(interp, &args[0])?;
                let path = want_str(&args[1])?;
                let parts = match args.get(2) {
                    None => Vec::new(),
                    Some(Value::Vec(v)) => v
                        .snapshot()
                        .iter()
                        .map(|x| match x {
                            Value::Str(s) => Ok(s.to_string()),
                            other => err(format!(
                                "write_parquet: partition_by must be List[Text], found {}",
                                other.type_name()
                            )),
                        })
                        .collect::<Result<Vec<_>, RuntimeError>>()?,
                    Some(other) => {
                        return err(format!(
                            "write_parquet: partition_by must be List[Text], found {}",
                            other.type_name()
                        ));
                    }
                };
                write_parquet_partitioned(&t, &path, &parts).map(|()| Value::Unit)
            }
            #[cfg(not(feature = "tables"))]
            {
                unavailable("Parquet")
            }
        }
        "explode" => explode_call(args, false),
        "explode_outer" => explode_call(args, true),
        "sql" => {
            #[cfg(feature = "tables")]
            {
                let schema = schema_name(result, path)?;
                let t = want_table(interp, &args[0])?;
                let query = want_str(&args[1])?;
                let fields = fields_of(interp, &schema)?;
                // RFC 0047 columnar lowering for the typed feature pipeline subset; any other
                // query continues through DataFusion unchanged.
                if let Some(out) =
                    crate::feature_sql::try_feature_pipeline(t.batch()?, &query, fields)?
                {
                    return table(schema.clone(), out);
                }
                let others = args[2..]
                    .iter()
                    .map(|a| want_table(interp, a))
                    .collect::<Result<Vec<_>, _>>()?;
                let others: Vec<RecordBatch> = others
                    .iter()
                    .map(|t| t.batch().cloned())
                    .collect::<Result<_, _>>()?;
                let others: Vec<&RecordBatch> = others.iter().collect();
                let out = run_sql(t.batch()?, &query, &others)?;
                table(schema.clone(), conform(&out, fields)?)
            }
            #[cfg(not(feature = "tables"))]
            {
                unavailable("SQL")
            }
        }
        "from_rows" => {
            let Ty::Table(schema) = result else {
                return err("`from_rows` needs a statically known row type");
            };
            let Value::Vec(rows) = &args[0] else {
                return err("`from_rows` needs a List");
            };
            let batch = rows_to_batch(fields_of(interp, schema)?, &rows.snapshot())?;
            table(schema.clone(), batch)
        }
        "from_json" => {
            let Ty::Table(schema) = result else {
                return err(
                    "`from_json` needs the row type in the annotation: `let t: Table[Row] = std.table.from_json(values)`",
                );
            };
            let Value::Vec(items) = &args[0] else {
                return err("`from_json` needs a List of std.json.Value");
            };
            let fields = fields_of(interp, schema)?;
            let mut rows = Vec::new();
            for (i, item) in items.snapshot().iter().enumerate() {
                let Value::Native(crate::value::Native::Json(j)) = item else {
                    return err(format!(
                        "`from_json`: item {i} is a {}, not a std.json.Value",
                        item.type_name()
                    ));
                };
                let mut cells = Vec::with_capacity(fields.len());
                for (name, ty) in fields {
                    let cell =
                        json_cell(j.as_object().and_then(|o| o.get(name)), ty).map_err(|e| {
                            RuntimeError::new(format!("`from_json`: row {i}, field `{name}`: {e}"))
                        })?;
                    cells.push((name.clone(), cell));
                }
                rows.push(Value::Struct(Arc::new(crate::value::StructVal {
                    name: schema.clone(),
                    fields: cells,
                })));
            }
            let batch = rows_to_batch(fields, &rows)?;
            table(schema.clone(), batch)
        }
        "to_rows" => {
            // A `List[Row]` is an immutable view over the Arrow buffers; materialising one
            // `StructVal` per row would dominate both time and peak RSS (RFC 0047 §4).
            let t = want_table(interp, &args[0])?;
            Ok(Value::row_view(t))
        }
        "map" => {
            if let Value::LazyTable(t) = &args[0] {
                return Ok(Value::LazyTable(Arc::new(
                    t.with_transform(LazyTransform::Map(args[1].clone())),
                )));
            }
            let t = want_table(interp, &args[0])?;
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            let rows = (0..t.rows())
                .map(|i| interp.apply(&args[1], vec![t.row(i)?]))
                .collect::<Result<Vec<_>, _>>()?;
            table(schema, rows_to_batch(fields, &rows)?)
        }
        "filter" => {
            if let Value::LazyTable(t) = &args[0] {
                return Ok(Value::LazyTable(Arc::new(
                    t.with_transform(LazyTransform::Filter(args[1].clone())),
                )));
            }
            let t = want_table(interp, &args[0])?;
            let mut keep = Vec::with_capacity(t.rows());
            for i in 0..t.rows() {
                match interp.apply(&args[1], vec![t.row(i)?])? {
                    Value::Bool(b) => keep.push(b),
                    other => {
                        return err(format!("filter predicate returned {}", other.type_name()));
                    }
                }
            }
            let batch = filter_record_batch(t.batch()?, &BooleanArray::from(keep))
                .map_err(io("filtering"))?;
            table(t.schema.clone(), batch)
        }
        "take" => {
            if let Value::LazyTable(t) = &args[0] {
                let n = match &args[1] {
                    Value::Int(n) if *n >= 0 => *n as usize,
                    Value::Int(_) => return err("`take` needs a count that is not negative"),
                    other => {
                        return err(format!(
                            "`take` needs a row count or a list of row numbers, found {}",
                            other.type_name()
                        ));
                    }
                };
                return Ok(Value::LazyTable(Arc::new(
                    t.with_transform(LazyTransform::Take(n)),
                )));
            }
            let t = want_table(interp, &args[0])?;
            // The count form is the lazy path too; an eager table keeps the first `n` rows.
            if let Value::Int(n) = &args[1] {
                let n = usize::try_from(*n)
                    .map_err(|_| RuntimeError::new("`take` needs a count that is not negative"))?;
                let n = n.min(t.rows());
                return table(t.schema.clone(), t.batch()?.slice(0, n));
            }
            let Value::Vec(items) = &args[1] else {
                return err("`take` needs a list of row numbers");
            };
            let mut rows = Vec::new();
            for v in items.snapshot() {
                let Value::Int(i) = v else {
                    return err("`take` needs whole numbers for the rows");
                };
                if i < 0 || i as u64 >= t.rows() as u64 {
                    return err(format!(
                        "`take`: row {i} is out of range; the table has {} row(s)",
                        t.rows()
                    ));
                }
                rows.push(i as u64);
            }
            let batch = take_record_batch(t.batch()?, &arrow::array::UInt64Array::from(rows))
                .map_err(io("taking rows"))?;
            table(t.schema.clone(), batch)
        }
        "sample" => {
            let t = want_table(interp, &args[0])?;
            let (Value::Int(n), Value::Int(seed)) = (&args[1], &args[2]) else {
                return err("`sample` needs whole numbers for the row count and the seed");
            };
            let (n, seed) = (*n, *seed);
            if n < 0 || n as u64 > t.rows() as u64 {
                return err(format!(
                    "`sample` asked for {n} row(s) of a table of {}; it has to be from 0 to the number of rows",
                    t.rows()
                ));
            }
            // The rows in a random order, none twice: a Fisher-Yates from the front, drawn by the generator of the seed.
            let g = crate::value::GeneratorVal::new(seed);
            let mut order: Vec<u64> = (0..t.rows() as u64).collect();
            for i in 0..n as usize {
                let j = i + g.below((order.len() - i) as u64) as usize;
                order.swap(i, j);
            }
            order.truncate(n as usize);
            let batch = take_record_batch(t.batch()?, &arrow::array::UInt64Array::from(order))
                .map_err(io("sampling"))?;
            table(t.schema.clone(), batch)
        }
        "with_column" => {
            let t = want_table(interp, &args[0])?;
            let name = want_str(&args[1])?;
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            let Some((_, ty)) = fields.iter().find(|(n, _)| n == &*name) else {
                return err(format!(
                    "`with_column` has no column `{name}` in its result"
                ));
            };
            let mut cells = Vec::with_capacity(t.rows());
            for i in 0..t.rows() {
                cells.push(interp.apply(&args[2], vec![t.row(i)?])?);
            }
            let added = build_column(ty, &cells)?;
            let current = t.batch()?.schema();
            let mut columns = Vec::with_capacity(fields.len());
            for (field, _) in fields {
                if *field == *name {
                    columns.push(added.clone());
                } else {
                    let i = current.index_of(field).map_err(|_| {
                        RuntimeError::new(format!("the table has no column `{field}`"))
                    })?;
                    columns.push(t.batch()?.column(i).clone());
                }
            }
            let batch = RecordBatch::try_new(schema_of(fields)?, columns)
                .map_err(io("adding the column"))?;
            table(schema.clone(), batch)
        }
        "dropna" => {
            let t = want_table(interp, &args[0])?;
            let columns = want_names(&args[1])?
                .iter()
                .map(|name| column_of(t.batch()?, name))
                .collect::<Result<Vec<_>, _>>()?;
            let keep: Vec<bool> = (0..t.rows())
                .map(|i| columns.iter().all(|c| !is_missing(c, i)))
                .collect();
            let batch = filter_record_batch(t.batch()?, &BooleanArray::from(keep))
                .map_err(io("filtering"))?;
            table(t.schema.clone(), batch)
        }
        "head" | "tail" => {
            let t = want_table(interp, &args[0])?;
            let Value::Int(n) = args[1] else {
                return err("the row count must be an integer");
            };
            let n = usize::try_from(n)
                .map_err(|_| RuntimeError::new(format!("`{name}` needs a count of zero or more")))?
                .min(t.rows());
            let start = if name == "head" { 0 } else { t.rows() - n };
            table(t.schema.clone(), t.batch()?.slice(start, n))
        }
        "sort_by" | "sort_by_desc" => {
            let t = want_table(interp, &args[0])?;
            let column = want_str(&args[1])?;
            let Some(i) = t.batch()?.schema().index_of(&column).ok() else {
                let names: Vec<_> = t
                    .batch()?
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect();
                return err(format!(
                    "no column `{column}` to sort by; the columns are {}",
                    names.join(", ")
                ));
            };
            let keys = [SortColumn {
                values: t.batch()?.column(i).clone(),
                options: Some(SortOptions {
                    descending: name == "sort_by_desc",
                    nulls_first: false,
                }),
            }];
            let order = lexsort_to_indices(&keys, None).map_err(io("sorting"))?;
            let batch = take_record_batch(t.batch()?, &order).map_err(io("sorting"))?;
            table(t.schema.clone(), batch)
        }
        "select" => {
            let t = want_table(interp, &args[0])?;
            let schema = schema_name(result, path)?;
            let batch = conform(t.batch()?, fields_of(interp, &schema)?)?;
            table(schema, batch)
        }
        "group_by" => {
            let t = want_table(interp, &args[0])?;
            let schema = schema_name(result, path)?;
            let out = group_by(t.batch()?, &want_names(&args[1])?, &want_names(&args[2])?)?;
            table(schema.clone(), conform(&out, fields_of(interp, &schema)?)?)
        }
        "left_join" | "inner_join" | "right_join" => {
            if !(3..=4).contains(&args.len()) {
                return err(format!(
                    "expected 3 or 4 arguments (two tables, the keys and an optional suffix), found {}",
                    args.len()
                ));
            }
            let a = want_table(interp, &args[0])?;
            let b = want_table(interp, &args[1])?;
            let keys = want_names(&args[2])?;
            let suffix = args.get(3).map(want_str).transpose()?;
            let kind = match name {
                "left_join" => JoinKind::Left,
                "right_join" => JoinKind::Right,
                _ => JoinKind::Inner,
            };
            let plan = telvax_hir::table_ops::join(
                kind,
                fields_of(interp, &a.schema)?,
                fields_of(interp, &b.schema)?,
                &keys,
                suffix.as_deref(),
            )
            .map_err(RuntimeError::new)?;
            let (ai, bi) = join_indices(a.batch()?, b.batch()?, &keys, kind)?;
            let mut cols = Vec::with_capacity(plan.sources.len());
            for (side, column) in &plan.sources {
                let (batch, indices) = match side {
                    Side::Left => (a.batch()?, &ai),
                    Side::Right => (b.batch()?, &bi),
                };
                cols.push(
                    take(&named_column(batch, column, name)?, indices, None)
                        .map_err(io("joining"))?,
                );
            }
            let staged =
                RecordBatch::try_new(staging_schema(&plan.fields)?, cols).map_err(io("joining"))?;
            let schema = schema_name(result, path)?;
            table(
                schema.clone(),
                conform(&staged, fields_of(interp, &schema)?)?,
            )
        }
        "pivot" => {
            if args.len() != 5 {
                return err(format!("expected 5 arguments, found {}", args.len()));
            }
            let t = want_table(interp, &args[0])?;
            let index = want_str(&args[1])?;
            let category = want_str(&args[2])?;
            let values = want_names(&args[3])?;
            let categories = want_names(&args[4])?;
            let input_fields = fields_of(interp, &t.schema)?;
            let result_fields =
                telvax_hir::table_ops::pivot(input_fields, &index, &category, &values, &categories)
                    .map_err(RuntimeError::new)?;
            let cols = pivot_columns(t.batch()?, &index, &category, &values, &categories)?;
            let staged = RecordBatch::try_new(staging_schema(&result_fields)?, cols)
                .map_err(io("pivoting"))?;
            let schema = schema_name(result, path)?;
            table(
                schema.clone(),
                conform(&staged, fields_of(interp, &schema)?)?,
            )
        }
        "melt" => {
            if args.len() != 5 {
                return err(format!("expected 5 arguments, found {}", args.len()));
            }
            let t = want_table(interp, &args[0])?;
            let ids = want_names(&args[1])?;
            let values = want_names(&args[2])?;
            let variable = want_str(&args[3])?;
            let value_name = want_str(&args[4])?;
            let input_fields = fields_of(interp, &t.schema)?;
            let result_fields =
                telvax_hir::table_ops::melt(input_fields, &ids, &values, &variable, &value_name)
                    .map_err(RuntimeError::new)?;
            let cols = melt_columns(t.batch()?, &ids, &values)?;
            let staged = RecordBatch::try_new(staging_schema(&result_fields)?, cols)
                .map_err(io("melting"))?;
            let schema = schema_name(result, path)?;
            table(
                schema.clone(),
                conform(&staged, fields_of(interp, &schema)?)?,
            )
        }
        "rolling" => {
            let t = want_table(interp, &args[0])?;
            let name = want_str(&args[1])?;
            let Value::Int(n) = args[2] else {
                return err("`rolling` needs a whole number of rows");
            };
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            rolling(interp, &t, schema, fields, &name, n, &args[3])
        }
        "rolling_by" => {
            let t = want_table(interp, &args[0])?;
            let name = want_str(&args[1])?;
            let time = want_str(&args[2])?;
            let seconds = match &args[3] {
                Value::Native(crate::value::Native::Duration(s)) => *s,
                other => {
                    return err(format!(
                        "`rolling_by` needs a Duration, found {}",
                        other.type_name()
                    ));
                }
            };
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            rolling_by(interp, &t, schema, fields, &name, &time, seconds, &args[4])
        }
        "resample" | "resample_in_zone" => {
            let t = want_table(interp, &args[0])?;
            let time = want_str(&args[1])?;
            let interval = want_str(&args[2])?;
            let column = want_str(&args[3])?;
            let zone = if name == "resample_in_zone" {
                Some(want_str(&args[4])?)
            } else {
                None
            };
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            resample(
                interp,
                &t,
                schema,
                fields,
                &time,
                &interval,
                &column,
                zone.as_deref(),
                &args[args.len() - 1],
            )
        }
        "shift" | "diff" => {
            let t = want_table(interp, &args[0])?;
            let column = want_str(&args[1])?;
            let Value::Int(n) = args[2] else {
                return err(format!("`{name}` needs a whole number of rows"));
            };
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            if name == "shift" {
                shift(&t, schema, fields, &column, n)
            } else {
                diff(&t, schema, fields, &column, n)
            }
        }
        "cum_sum" | "rank" => {
            let t = want_table(interp, &args[0])?;
            let column = want_str(&args[1])?;
            let schema = schema_name(result, path)?;
            let fields = fields_of(interp, &schema)?;
            if name == "cum_sum" {
                cum_sum(&t, schema, fields, &column)
            } else {
                rank(&t, schema, fields, &column)
            }
        }
        "concat" => {
            let (a, b) = (want_table(interp, &args[0])?, want_table(interp, &args[1])?);
            if a.schema != b.schema {
                return err(format!(
                    "`concat` needs two tables with the same rows, found `Table[{}]` and `Table[{}]`",
                    a.schema, b.schema
                ));
            }
            let ab = a.batch()?.clone();
            let bb = b.batch()?.clone();
            let batch = concat_batches(&ab.schema(), [&ab, &bb]).map_err(io("concatenating"))?;
            table(a.schema.clone(), batch)
        }
        other => err(format!(
            "std function `std::table::{other}` is not implemented by the runtime"
        )),
    }
}

/// The value of a field of `from_json`: the JSON converted to the type of the field. A number or a text becomes what the
/// field holds (`"12.5"` a `Float`, `12` a `Text`); a missing or `null` value is `None` for a `T?` field.
fn json_cell(j: Option<&serde_json::Value>, ty: &Ty) -> Result<Value, String> {
    use serde_json::Value as J;
    if let Ty::Option(inner) = ty {
        return match j {
            None | Some(J::Null) => Ok(Value::none()),
            Some(v) => json_cell(Some(v), inner).map(Value::some),
        };
    }
    let Some(j) = j.filter(|v| !v.is_null()) else {
        return Err(format!(
            "it is missing or null; declare the field `{ty}?` to allow that"
        ));
    };
    let text = |j: &J| -> Option<String> {
        match j {
            J::String(s) => Some(s.trim().to_string()),
            _ => None,
        }
    };
    match ty {
        Ty::Prim(p) if p.is_text() => Ok(Value::str(match j {
            J::String(s) => s.clone(),
            other => other.to_string(),
        })),
        Ty::Prim(Prim::Bool) => match j {
            J::Bool(b) => Ok(Value::Bool(*b)),
            J::String(s) if s.trim() == "true" => Ok(Value::Bool(true)),
            J::String(s) if s.trim() == "false" => Ok(Value::Bool(false)),
            other => Err(format!("{other} is not a Bool")),
        },
        Ty::Prim(p) if p.is_float() => j
            .as_f64()
            .or_else(|| text(j).and_then(|s| s.parse::<f64>().ok()))
            .map(Value::Float)
            .ok_or_else(|| format!("{j} is not a number")),
        Ty::Prim(_) => j
            .as_i64()
            .or_else(|| j.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64))
            .or_else(|| text(j).and_then(|s| s.parse::<i64>().ok()))
            .map(Value::Int)
            .ok_or_else(|| format!("{j} is not a whole number")),
        other => Err(format!(
            "a field of type `{other}` cannot be read from JSON by `from_json`"
        )),
    }
}
