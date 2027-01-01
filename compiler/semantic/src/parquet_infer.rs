//! The columns of a Parquet file, read from its footer while the program is checked, so
//! `let t = table.read_parquet("data.parquet")` needs no row type (RFC 0056 §3).
//!
//! Only the Arrow schema in the Parquet footer is read: no row groups or column data are
//! decoded. The resulting field types match the runtime reader's Arrow-to-Telvax mapping, and
//! `nullable` on an Arrow field becomes `T?`.

use std::fs::File;

use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::csv_infer::{RESERVED, is_identifier};
use crate::ty::{Prim, Ty};

/// Why check-time inference of `read_parquet` failed. The checker turns this into a named
/// diagnostic (`E-PARQUET-PATH` or `E-PARQUET-TYPE`).
#[derive(Debug)]
pub enum Error {
    /// The file is missing, unreadable, or not a Parquet file.
    Path(String),
    /// A column has an Arrow type that has no Telvax field type.
    Type(String),
}

/// The columns of the Parquet file at `path`, in file order.
pub fn infer_columns(path: &str) -> Result<Vec<(String, Ty)>, Error> {
    let file = File::open(path).map_err(|e| Error::Path(e.to_string()))?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| Error::Path(e.to_string()))?;
    let schema = builder.schema();
    let mut fields: Vec<(String, Ty)> = Vec::new();
    for field in schema.fields() {
        let name = field.name();
        let usable = is_identifier(name)
            && !RESERVED.contains(&name.as_str())
            && !fields.iter().any(|(n, _)| n == name);
        if !usable {
            continue;
        }
        let base = base_type(field.data_type())
            .map_err(|msg| Error::Type(format!("column `{name}` has unsupported type `{msg}`")))?;
        let ty = if field.is_nullable() {
            Ty::Option(Box::new(base))
        } else {
            base
        };
        fields.push((name.clone(), ty));
    }
    if fields.is_empty() {
        return Err(Error::Type("no usable column in the file".into()));
    }
    Ok(fields)
}

pub(crate) fn base_type(dt: &DataType) -> Result<Ty, String> {
    Ok(match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => Ty::Prim(Prim::I64),
        DataType::Float16 | DataType::Float32 | DataType::Float64 => Ty::Prim(Prim::F64),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ty::Prim(Prim::Str),
        DataType::Boolean => Ty::Prim(Prim::Bool),
        DataType::Date32 | DataType::Date64 => Ty::Prim(Prim::Date),
        DataType::Timestamp(..) => Ty::Prim(Prim::Timestamp),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            Ty::Named("Bytes".into())
        }
        other => return Err(describe(other)),
    })
}

/// How an unsupported Arrow type is shown in the diagnostic.
pub(crate) fn describe(dt: &DataType) -> String {
    match dt {
        DataType::Decimal32(p, s) => format!("Decimal32({p}, {s})"),
        DataType::Decimal64(p, s) => format!("Decimal64({p}, {s})"),
        DataType::Decimal128(p, s) => format!("Decimal128({p}, {s})"),
        DataType::Decimal256(p, s) => format!("Decimal256({p}, {s})"),
        DataType::Dictionary(k, v) => format!("Dictionary({}, {})", describe(k), describe(v)),
        DataType::List(f) => format!("List({})", describe(f.data_type())),
        DataType::LargeList(f) => format!("LargeList({})", describe(f.data_type())),
        DataType::Struct(_) => "Struct".into(),
        DataType::Map(..) => "Map".into(),
        DataType::Union(..) => "Union".into(),
        DataType::FixedSizeBinary(n) => format!("FixedSizeBinary({n})"),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_missing_file_is_a_path_error() {
        let err = infer_columns("/tmp/telvax-does-not-exist-9999.parquet").unwrap_err();
        assert!(matches!(err, Error::Path(_)));
    }

    #[test]
    fn describe_formats_decimal_like_the_docs() {
        assert_eq!(describe(&DataType::Decimal128(10, 2)), "Decimal128(10, 2)");
    }

    #[test]
    fn reads_the_arrow_schema_from_a_parquet_footer() {
        use parquet::file::properties::WriterProperties;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let path = std::env::temp_dir().join(format!("tvx-footer-{}.parquet", std::process::id()));
        let schema = Arc::new(
            parse_message_type(
                "message schema {
                    REQUIRED INT64 row_idx;
                    REQUIRED INT64 transaction_id;
                    REQUIRED INT64 customer_id;
                    REQUIRED INT64 merchant_id;
                    OPTIONAL DOUBLE amount;
                    REQUIRED INT64 transaction_timestamp;
                    OPTIONAL BINARY country_code (UTF8);
                    REQUIRED BINARY payment_method (UTF8);
                    OPTIONAL INT64 device_id;
                    REQUIRED BOOLEAN is_fraud;
                }",
            )
            .unwrap(),
        );
        let file = File::create(&path).unwrap();
        let writer =
            SerializedFileWriter::new(file, schema, WriterProperties::builder().build().into())
                .unwrap();
        writer.close().unwrap();
        let cols = infer_columns(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();
        let shown: Vec<String> = cols.iter().map(|(n, t)| format!("{n}: {t}")).collect();
        assert_eq!(
            shown,
            [
                "row_idx: Int",
                "transaction_id: Int",
                "customer_id: Int",
                "merchant_id: Int",
                "amount: Float?",
                "transaction_timestamp: Int",
                "country_code: Text?",
                "payment_method: Text",
                "device_id: Int?",
                "is_fraud: Bool",
            ]
        );
    }
}
