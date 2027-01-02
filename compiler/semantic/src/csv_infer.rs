//! The columns of a CSV file, read while the program is checked, so `let t = read_csv("data.csv")`
//! needs no row type.
//!
//! The rules are the strictest ones the runtime also accepts: a column is `Int` when every value is
//! an integer, `Float` when every value is a number, `Bool` when every value is `true` or `false`,
//! and `Text` otherwise. Every column is `T?`: the same table is often read from several files
//! (`read_csv` of each year, joined with `concat`), and another file may have empty values the first
//! does not. A column of whole numbers with empty values is `Float?`: a missing value marks a
//! measurement, and the same column of another file often has decimals. A program that wants a
//! column that cannot be empty writes the row type. Reading the whole file is what makes the result
//! the same as what the reader later sees.

use std::fs::File;
use std::io::{BufRead, BufReader};

use crate::ty::{Prim, Ty};

/// Words a column cannot be named after, because a program cannot use them as a field.
pub(crate) const RESERVED: &[&str] = &[
    "import", "from", "fn", "async", "await", "let", "var", "enum", "trait", "extend", "match",
    "case", "return", "break", "continue", "pass", "if", "elif", "else", "for", "in", "is",
    "while", "and", "or", "not", "type", "true", "false", "None", "self",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// No value seen yet.
    Unknown,
    Int,
    Float,
    Bool,
    Text,
}

struct Column {
    name: String,
    kind: Kind,
    empty: bool,
}

/// The columns of the CSV file at `path` as fields of a row, in file order. Columns whose name is
/// not an identifier, is a reserved word or repeats an earlier one are left out. `None` when the
/// file cannot be read or has no usable column.
pub fn infer_columns(path: &str) -> Option<Vec<(String, Ty)>> {
    let file = File::open(path).ok()?;
    let mut records = Records::new(BufReader::new(file));
    let header = records.next()?;
    let mut columns: Vec<Column> = header
        .into_iter()
        .map(|name| Column {
            name,
            kind: Kind::Unknown,
            empty: false,
        })
        .collect();
    for record in records {
        for (i, column) in columns.iter_mut().enumerate() {
            let cell = record.get(i).map_or("", String::as_str);
            if cell.is_empty() {
                column.empty = true;
            } else {
                column.kind = widen(column.kind, cell);
            }
        }
    }
    let mut fields: Vec<(String, Ty)> = Vec::new();
    for column in columns {
        let usable = is_identifier(&column.name)
            && !RESERVED.contains(&column.name.as_str())
            && !fields.iter().any(|(n, _)| *n == column.name);
        if !usable {
            continue;
        }
        let prim = match column.kind {
            Kind::Int if column.empty => Prim::F64,
            Kind::Int => Prim::I64,
            Kind::Float => Prim::F64,
            Kind::Bool => Prim::Bool,
            Kind::Text | Kind::Unknown => Prim::Str,
        };
        fields.push((column.name, Ty::Option(Box::new(Ty::Prim(prim)))));
    }
    (!fields.is_empty()).then_some(fields)
}

pub(crate) fn is_identifier(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// The kind of a column after one more non-empty value.
fn widen(kind: Kind, cell: &str) -> Kind {
    let seen = if is_bool(cell) {
        Kind::Bool
    } else if is_int(cell) {
        Kind::Int
    } else if is_float(cell) {
        Kind::Float
    } else {
        Kind::Text
    };
    match (kind, seen) {
        (Kind::Unknown, k) => k,
        (a, b) if a == b => a,
        (Kind::Int, Kind::Float) | (Kind::Float, Kind::Int) => Kind::Float,
        _ => Kind::Text,
    }
}

fn is_bool(s: &str) -> bool {
    s == "true" || s == "false"
}

fn is_int(s: &str) -> bool {
    let digits = s.strip_prefix('-').unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && s.parse::<i64>().is_ok()
}

/// A decimal number: digits with a point and/or an exponent, or an integer too large for `Int`.
fn is_float(s: &str) -> bool {
    let body = s.strip_prefix('-').unwrap_or(s);
    let (mantissa, exponent) = match body.split_once(['e', 'E']) {
        Some((m, e)) => (m, Some(e)),
        None => (body, None),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (mantissa, None),
    };
    let digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit());
    let has_digit = !whole.is_empty() || fraction.is_some_and(|f| !f.is_empty());
    let exponent_ok = exponent.is_none_or(|e| {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        !e.is_empty() && digits(e)
    });
    has_digit && digits(whole) && fraction.is_none_or(digits) && exponent_ok
}

/// The records of a CSV text: fields separated by commas, `"` quoting with `""` for a quote, and
/// line breaks allowed inside quotes. Blank lines are skipped, as the reader does.
struct Records<R: BufRead> {
    bytes: std::io::Bytes<R>,
}

impl<R: BufRead> Records<R> {
    fn new(reader: R) -> Self {
        Records {
            bytes: reader.bytes(),
        }
    }
}

impl<R: BufRead> Iterator for Records<R> {
    type Item = Vec<String>;

    fn next(&mut self) -> Option<Vec<String>> {
        loop {
            let mut record: Vec<String> = Vec::new();
            let mut field: Vec<u8> = Vec::new();
            let mut quoted = false;
            let mut was_quoted = false;
            let mut any = false;
            let mut pending: Option<u8> = None;
            loop {
                let byte = match pending.take() {
                    Some(b) => Some(b),
                    None => match self.bytes.next() {
                        Some(Ok(b)) => Some(b),
                        Some(Err(_)) | None => None,
                    },
                };
                let Some(b) = byte else {
                    if !any && field.is_empty() && record.is_empty() {
                        return None;
                    }
                    break;
                };
                any = true;
                if quoted {
                    if b == b'"' {
                        match self.bytes.next() {
                            Some(Ok(b'"')) => field.push(b'"'),
                            Some(Ok(other)) => {
                                quoted = false;
                                pending = Some(other);
                            }
                            _ => quoted = false,
                        }
                    } else {
                        field.push(b);
                    }
                    continue;
                }
                match b {
                    b'"' if field.is_empty() && !was_quoted => {
                        quoted = true;
                        was_quoted = true;
                    }
                    b',' => {
                        record.push(String::from_utf8_lossy(&field).into_owned());
                        field.clear();
                        was_quoted = false;
                    }
                    b'\r' => {}
                    b'\n' => break,
                    other => field.push(other),
                }
            }
            if record.is_empty() && field.is_empty() && !was_quoted {
                // A blank line: look at the next one.
                continue;
            }
            record.push(String::from_utf8_lossy(&field).into_owned());
            return Some(record);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records(text: &str) -> Vec<Vec<String>> {
        Records::new(text.as_bytes()).collect()
    }

    #[test]
    fn quotes_commas_and_line_breaks_inside_fields() {
        assert_eq!(
            records("a,b\n\"x,y\",\"say \"\"hi\"\"\"\n\"two\nlines\",3\r\n\n"),
            [
                vec!["a", "b"],
                vec!["x,y", "say \"hi\""],
                vec!["two\nlines", "3"]
            ]
        );
    }

    #[test]
    fn numbers_are_ints_or_floats() {
        assert!(is_int("-12") && is_int("0") && !is_int("1.0") && !is_int("+1") && !is_int("-"));
        assert!(is_float("1.5") && is_float("-.5") && is_float("2e10") && is_float("1.5E-3"));
        assert!(!is_float("") && !is_float(".") && !is_float("1e") && !is_float("nan"));
        assert!(is_float("99999999999999999999"));
    }

    #[test]
    fn a_column_of_whole_numbers_with_gaps_is_float() {
        let path = std::env::temp_dir().join(format!("tvx-infer-{}.csv", std::process::id()));
        std::fs::write(
            &path,
            "id,gap,flag,name,when,all_empty,type\n1,2,true,ann,x,,1\n2,,false,\"b,c\",y,,2\n",
        )
        .unwrap();
        let fields = infer_columns(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();
        let shown: Vec<String> = fields.iter().map(|(n, t)| format!("{n}: {t}")).collect();
        // `type` is a reserved word, so it is not a column of the row.
        assert_eq!(
            shown,
            [
                "id: Int?",
                "gap: Float?",
                "flag: Bool?",
                "name: Text?",
                "when: Text?",
                "all_empty: Text?"
            ]
        );
    }

    #[test]
    fn kinds_widen_from_int_to_float_to_text() {
        assert!(widen(Kind::Int, "2") == Kind::Int);
        assert!(widen(Kind::Int, "2.5") == Kind::Float);
        assert!(widen(Kind::Float, "7") == Kind::Float);
        assert!(widen(Kind::Float, "abc") == Kind::Text);
        assert!(widen(Kind::Bool, "1") == Kind::Text);
    }
}
