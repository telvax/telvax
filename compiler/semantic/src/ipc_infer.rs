//! The columns of an Arrow IPC (Feather v2) file, read from its schema while the program is
//! checked, so `parts = table.read_ipc_batches("data.feather", 65536)` needs no row type (#748).

use std::fs::File;

use arrow_ipc::reader::FileReader;

use crate::csv_infer::{RESERVED, is_identifier};
use crate::parquet_infer::{base_type, describe};
use crate::ty::Ty;

/// The columns of the IPC file at `path`, in file order.
pub fn infer_columns(path: &str) -> Result<Vec<(String, Ty)>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let reader = FileReader::try_new(file, None).map_err(|e| e.to_string())?;
    let schema = reader.schema();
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
            .map_err(|msg| format!("column `{name}` has unsupported type `{msg}`"))?;
        let ty = if field.is_nullable() {
            Ty::Option(Box::new(base))
        } else {
            base
        };
        fields.push((name.clone(), ty));
    }
    if fields.is_empty() {
        return Err("no usable column in the file".into());
    }
    Ok(fields)
}

/// Keep `describe` reachable from this module for diagnostics parity with Parquet.
#[allow(dead_code)]
fn _describe(dt: &arrow_schema::DataType) -> String {
    describe(dt)
}
