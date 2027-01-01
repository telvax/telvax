#![allow(clippy::duplicated_attributes)]
#![allow(clippy::duplicated_attributes)]
#![allow(clippy::duplicated_attributes)]
#![allow(clippy::duplicated_attributes)]
#![allow(clippy::duplicated_attributes)]
#![allow(clippy::empty_line_after_doc_comments)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::missing_safety_doc)]
//! Ponte C-ABI para o backend nativo (MLIR/LLVM) de `std.text` e `std.db.sqlite`.
//!
//! O compilador nativo baixa chamadas a essas funções diretamente para símbolos `tv_std_*`,
//! eliminando o interpretador tree-walker em loops de strings e de acesso ao SQLite — a causa
//! raiz das derrotas de `co064` e `pc002` (#706/#709).

use std::sync::Mutex;

static SQLITE_CONNS: Mutex<Vec<rusqlite::Connection>> = Mutex::new(Vec::new());

unsafe fn slice<'a>(p: *const u8, n: i64) -> &'a str {
    if p.is_null() || n <= 0 {
        return "";
    }
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(p, n as usize)) }
}

unsafe fn out_text(s: &str, out_ptr: *mut *const u8, out_len: *mut i64) {
    let boxed: &'static [u8] = Box::leak(s.as_bytes().to_vec().into_boxed_slice());
    unsafe {
        *out_ptr = boxed.as_ptr();
        *out_len = boxed.len() as i64;
    }
}

/// `std.text.{replace_all, normalize, strip_accents, unescape_html, remove_emoji, clean_whitespace}`:
/// op = 2 replace_all(a, b, c), 3 normalize(a, b), 4 strip_accents(a),
/// 5 unescape_html(a), 6 remove_emoji(a), 7 clean_whitespace(a), 8 lowercase(a), 9 uppercase(a).
/// Devolve 0 em sucesso, 1 em erro; o resultado sai em `(out_ptr, out_len)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_std_text(
    op: i32,
    a: *const u8,
    a_len: i64,
    b: *const u8,
    b_len: i64,
    c: *const u8,
    c_len: i64,
    out_ptr: *mut *const u8,
    out_len: *mut i64,
) -> i32 {
    let s = unsafe { slice(a, a_len) };
    let p = unsafe { slice(b, b_len) };
    let q = unsafe { slice(c, c_len) };
    let result = (|| -> Option<String> {
        Some(match op {
            2 => {
                let re = crate::std_impl::pattern(p).ok()?;
                let repl = crate::std_impl::replacement_py_to_rust(q);
                re.replace_all(s, repl.as_str()).ok()?
            }
            3 => {
                use unicode_normalization::UnicodeNormalization;
                match p {
                    "NFC" => s.nfc().collect(),
                    "NFD" => s.nfd().collect(),
                    "NFKC" => s.nfkc().collect(),
                    "NFKD" => s.nfkd().collect(),
                    _ => return None,
                }
            }
            4 => {
                use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
                s.nfd().filter(|ch| !is_combining_mark(*ch)).collect()
            }
            5 => crate::std_impl::unescape_html(s),
            6 => crate::std_impl::remove_emoji(s),
            7 => s.split_whitespace().collect::<Vec<_>>().join(" "),
            8 => s.to_lowercase(),
            9 => s.to_uppercase(),
            _ => return None,
        })
    })();
    match result {
        Some(r) => {
            unsafe { out_text(&r, out_ptr, out_len) };
            0
        }
        None => 1,
    }
}

/// `std.text.matches(text, pattern)`: 1 = casou, 0 = não casou, -1 = padrão inválido.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_std_matches(a: *const u8, a_len: i64, b: *const u8, b_len: i64) -> i32 {
    let s = unsafe { slice(a, a_len) };
    let p = unsafe { slice(b, b_len) };
    match crate::std_impl::pattern(p)
        .and_then(|re| re.is_match(s).map_err(crate::RuntimeError::new))
    {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(_) => -1,
    }
}

/// `std.text.to_int(text)`: parsed value, or `i64::MIN` when not an integer (`None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_std_to_int(a: *const u8, a_len: i64) -> i64 {
    unsafe { slice(a, a_len) }
        .trim()
        .parse::<i64>()
        .unwrap_or(i64::MIN)
}

/// Abre um arquivo SQLite e devolve um handle (>=0) ou -1 em erro.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_sqlite_open(path: *const u8, path_len: i64) -> i64 {
    let path = unsafe { slice(path, path_len) };
    let Ok(conn) = rusqlite::Connection::open(path) else {
        return -1;
    };
    let mut guard = SQLITE_CONNS.lock().unwrap_or_else(|e| e.into_inner());
    guard.push(conn);
    (guard.len() - 1) as i64
}

/// Executa um statement (ou script sem parâmetros). Devolve linhas afetadas, ou -1 em erro.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_sqlite_exec(
    handle: i64,
    sql: *const u8,
    sql_len: i64,
    params_json: *const u8,
    params_len: i64,
) -> i64 {
    let sql = unsafe { slice(sql, sql_len) };
    let pjson = unsafe { slice(params_json, params_len) };
    let guard = SQLITE_CONNS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(conn) = guard.get(handle as usize) else {
        return -1;
    };
    if pjson.trim().is_empty() {
        if sql.contains(';') {
            return if conn.execute_batch(sql).is_ok() {
                0
            } else {
                -1
            };
        }
        return conn.execute(sql, []).map_or(-1, |n| n as i64);
    }
    let Ok(serde_json::Value::Array(items)) = serde_json::from_str::<serde_json::Value>(pjson)
    else {
        return -1;
    };
    let vals: Vec<rusqlite::types::Value> = items
        .iter()
        .map(|v| match v {
            serde_json::Value::String(s) => rusqlite::types::Value::Text(s.clone()),
            serde_json::Value::Number(n) => rusqlite::types::Value::Text(n.to_string()),
            serde_json::Value::Bool(b) => rusqlite::types::Value::Integer(i64::from(*b)),
            serde_json::Value::Null => rusqlite::types::Value::Null,
            other => rusqlite::types::Value::Text(other.to_string()),
        })
        .collect();
    let refs: Vec<&dyn rusqlite::ToSql> = vals.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
    conn.execute(sql, refs.as_slice()).map_or(-1, |n| n as i64)
}

/// Executa um SELECT e devolve as linhas como JSON em `(out_ptr, out_len)`; -1 em erro.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_sqlite_query(
    handle: i64,
    sql: *const u8,
    sql_len: i64,
    params_json: *const u8,
    params_len: i64,
    out_ptr: *mut *const u8,
    out_len: *mut i64,
) -> i64 {
    let sql = unsafe { slice(sql, sql_len) };
    let pjson = unsafe { slice(params_json, params_len) };
    let guard = SQLITE_CONNS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(conn) = guard.get(handle as usize) else {
        return -1;
    };
    let vals: Vec<rusqlite::types::Value> = if pjson.trim().is_empty() {
        Vec::new()
    } else {
        let Ok(serde_json::Value::Array(items)) = serde_json::from_str::<serde_json::Value>(pjson)
        else {
            return -1;
        };
        items
            .iter()
            .map(|v| match v {
                serde_json::Value::String(s) => rusqlite::types::Value::Text(s.clone()),
                serde_json::Value::Number(n) => rusqlite::types::Value::Text(n.to_string()),
                serde_json::Value::Bool(b) => rusqlite::types::Value::Integer(i64::from(*b)),
                serde_json::Value::Null => rusqlite::types::Value::Null,
                other => rusqlite::types::Value::Text(other.to_string()),
            })
            .collect()
    };
    let refs: Vec<&dyn rusqlite::ToSql> = vals.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
    let Ok(mut stmt) = conn.prepare(sql) else {
        return -1;
    };
    let cols: Vec<String> = stmt
        .column_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let Ok(rows) = stmt.query_map(refs.as_slice(), |row| {
        use rusqlite::types::ValueRef;
        let mut map = serde_json::Map::new();
        for (i, name) in cols.iter().enumerate() {
            let v = match row.get_ref(i)? {
                ValueRef::Null => serde_json::Value::Null,
                ValueRef::Integer(x) => serde_json::json!(x),
                ValueRef::Real(x) => serde_json::json!(x),
                ValueRef::Text(b) => serde_json::json!(String::from_utf8_lossy(b)),
                ValueRef::Blob(b) => serde_json::json!(b),
            };
            map.insert(name.clone(), v);
        }
        Ok(serde_json::Value::Object(map))
    }) else {
        return -1;
    };
    let mut out = Vec::new();
    for r in rows {
        let Ok(v) = r else { return -1 };
        out.push(v);
    }
    let text = serde_json::Value::Array(out).to_string();
    let n = text.len() as i64;
    unsafe { out_text(&text, out_ptr, out_len) };
    n
}
