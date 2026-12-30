//! `std.db.sqlite`: cliente SQLite local para backends como `pc002-data-backend` (#709).

use std::sync::{Arc, Mutex};

use crate::value::{Native, Value};

pub(crate) type SqliteConn = Arc<Mutex<rusqlite::Connection>>;

fn want_str(v: &Value) -> Result<String, crate::RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => Err(crate::RuntimeError::new(format!(
            "expected Text, found {}",
            other.type_name()
        ))),
    }
}

pub(crate) fn params_of(
    args: &[Value],
) -> Result<Vec<rusqlite::types::Value>, crate::RuntimeError> {
    let Some(v) = args.first() else {
        return Ok(Vec::new());
    };
    match v {
        Value::Str(json) => {
            let parsed: serde_json::Value = serde_json::from_str(json).map_err(|e| {
                crate::RuntimeError::new(format!("std.db.sqlite: invalid params JSON: {e}"))
            })?;
            let serde_json::Value::Array(items) = parsed else {
                return Err(crate::RuntimeError::new(
                    "std.db.sqlite: params JSON must be an array",
                ));
            };
            Ok(items
                .into_iter()
                .map(|p| match p {
                    serde_json::Value::String(s) => rusqlite::types::Value::Text(s),
                    serde_json::Value::Number(n) => rusqlite::types::Value::Text(n.to_string()),
                    serde_json::Value::Bool(b) => rusqlite::types::Value::Integer(i64::from(b)),
                    serde_json::Value::Null => rusqlite::types::Value::Null,
                    other => rusqlite::types::Value::Text(other.to_string()),
                })
                .collect())
        }
        Value::Vec(items) => items
            .snapshot()
            .iter()
            .map(|p| {
                Ok(match p {
                    Value::Str(s) => rusqlite::types::Value::Text(s.to_string()),
                    Value::Int(i) => rusqlite::types::Value::Integer(*i),
                    Value::Float(x) => rusqlite::types::Value::Real(*x),
                    Value::Bool(b) => rusqlite::types::Value::Integer(i64::from(*b)),
                    Value::Enum(e) if e.variant == "None" => rusqlite::types::Value::Null,
                    other => {
                        return Err(crate::RuntimeError::new(format!(
                            "std.db.sqlite: unsupported param type {}",
                            other.type_name()
                        )));
                    }
                })
            })
            .collect(),
        _ => Err(crate::RuntimeError::new(
            "std.db.sqlite: params must be a List or a JSON Text array",
        )),
    }
}

fn cell(row: &rusqlite::Row<'_>, i: usize) -> rusqlite::Result<serde_json::Value> {
    use rusqlite::types::ValueRef;
    Ok(match row.get_ref(i)? {
        ValueRef::Null => serde_json::Value::Null,
        ValueRef::Integer(x) => serde_json::json!(x),
        ValueRef::Real(x) => serde_json::json!(x),
        ValueRef::Text(b) => serde_json::json!(String::from_utf8_lossy(b)),
        ValueRef::Blob(b) => serde_json::json!(b),
    })
}

pub(crate) fn execute(
    conn: &rusqlite::Connection,
    sql: &str,
    params: &[Value],
) -> Result<Value, crate::RuntimeError> {
    if params.is_empty() && sql.contains(';') {
        conn.execute_batch(sql)
            .map_err(|e| crate::RuntimeError::new(format!("SQLite script failed: {e}")))?;
        return Ok(Value::Ok(Box::new(Value::Int(0))));
    }
    let owned = params_of(params)?;
    let refs: Vec<&dyn rusqlite::ToSql> = owned.iter().map(|p| p as &dyn rusqlite::ToSql).collect();
    let n = conn
        .execute(sql, refs.as_slice())
        .map_err(|e| crate::RuntimeError::new(format!("SQLite execute failed: {e}")))?;
    Ok(Value::Ok(Box::new(Value::Int(n as i64))))
}

pub(crate) fn query(
    conn: &rusqlite::Connection,
    sql: &str,
    params: &[Value],
) -> Result<Value, crate::RuntimeError> {
    let mut stmt = conn
        .prepare(sql)
        .map_err(|e| crate::RuntimeError::new(format!("SQLite prepare failed: {e}")))?;
    let cols: Vec<String> = stmt
        .column_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let owned = params_of(params)?;
    let refs: Vec<&dyn rusqlite::ToSql> = owned.iter().map(|p| p as &dyn rusqlite::ToSql).collect();
    let rows = stmt
        .query_map(refs.as_slice(), |row| {
            let mut map = serde_json::Map::new();
            for (i, col) in cols.iter().enumerate() {
                map.insert(col.clone(), cell(row, i)?);
            }
            Ok(serde_json::Value::Object(map))
        })
        .map_err(|e| crate::RuntimeError::new(format!("SQLite query failed: {e}")))?;
    let mut out = Vec::new();
    for r in rows {
        match r {
            Ok(v) => out.push(v),
            Err(e) => {
                return Ok(Value::Err(Box::new(Value::str(format!(
                    "SQLite row failed: {e}"
                )))));
            }
        }
    }
    Ok(Value::Ok(Box::new(Value::str(
        serde_json::Value::Array(out).to_string(),
    ))))
}

pub(crate) fn call(name: &str, args: &[Value]) -> Result<Value, crate::RuntimeError> {
    let f = name.strip_prefix("std::db::sqlite::").unwrap_or(name);
    match f {
        "open" => {
            if args.len() != 1 {
                return Err(crate::RuntimeError::new("std.db.sqlite.open takes a path"));
            }
            let path = want_str(&args[0])?;
            let conn = rusqlite::Connection::open(&path).map_err(|e| {
                crate::RuntimeError::new(format!("cannot open SQLite `{path}`: {e}"))
            })?;
            Ok(Value::Ok(Box::new(Value::Native(Native::Sqlite(
                Arc::new(Mutex::new(conn)),
            )))))
        }
        "exec_raw" | "query_raw" => {
            if !(2..=3).contains(&args.len()) {
                return Err(crate::RuntimeError::new(format!(
                    "std.db.sqlite.{f} takes a path, a SQL statement and optional params"
                )));
            }
            let path = want_str(&args[0])?;
            let sql = want_str(&args[1])?;
            let conn = rusqlite::Connection::open(&path).map_err(|e| {
                crate::RuntimeError::new(format!("cannot open SQLite `{path}`: {e}"))
            })?;
            let params = &args[2..];
            if f == "exec_raw" {
                return execute(&conn, &sql, params).map(|v| match v {
                    Value::Ok(inner) => *inner,
                    other => other,
                });
            }
            query(&conn, &sql, params).map(|v| match v {
                Value::Ok(inner) => *inner,
                other => other,
            })
        }
        "query" | "execute" => {
            if !(2..=3).contains(&args.len()) {
                return Err(crate::RuntimeError::new(format!(
                    "std.db.sqlite.{f} takes a path, a SQL statement and optional params"
                )));
            }
            let path = want_str(&args[0])?;
            let sql = want_str(&args[1])?;
            let conn = rusqlite::Connection::open(&path).map_err(|e| {
                crate::RuntimeError::new(format!("cannot open SQLite `{path}`: {e}"))
            })?;
            let params = &args[2..];
            if f == "execute" {
                execute(&conn, &sql, params)
            } else {
                query(&conn, &sql, params)
            }
        }
        _ => Err(crate::RuntimeError::new(format!(
            "std.db.sqlite has no function `{f}`"
        ))),
    }
}
