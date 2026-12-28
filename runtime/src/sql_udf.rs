//! UDFs nativas registradas em `std.table.sql` para substituir UDFs Python do Spark
//! sem ponte Python↔JVM (#703 / RFC 0058): parsing ISO-8601 (`aniso8601`), normalização
//! Unicode (`unicodedata`), Levenshtein (`distance`) e extração de campo JSON.
//!
//! Os callbacks recebem as colunas `StringArray` e o índice da linha: zero alocação por
//! linha no despacho (uma melhoria medida em `co001/transform-videos-report.py` 1M linhas).

use std::sync::Arc;

use arrow::array::{Array, Int64Array, StringArray};
use arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result as DfResult, ScalarValue};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

type TextFn = fn(&[&StringArray], usize) -> Option<String>;
type IntFn = fn(&[&StringArray], usize) -> Option<i64>;

#[derive(Debug)]
struct TextUdf {
    name: &'static str,
    signature: Signature,
    func: TextFn,
}

impl PartialEq for TextUdf {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}
impl Eq for TextUdf {}
impl std::hash::Hash for TextUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

fn string_args(args: &[ColumnarValue], len: usize) -> DfResult<Vec<Arc<StringArray>>> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        let arr: Arc<StringArray> = match arg {
            ColumnarValue::Array(a) => a
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| DataFusionError::Execution("tvx udf: expected Text array".into()))?
                .clone()
                .into(),
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                Arc::new(StringArray::from_iter(std::iter::repeat_n(v.clone(), len)))
            }
            ColumnarValue::Scalar(v) => {
                return Err(DataFusionError::Execution(format!(
                    "tvx udf: expected Text scalar, got {v}"
                )));
            }
        };
        out.push(arr);
    }
    Ok(out)
}

impl TextUdf {
    fn new(name: &'static str, n: usize, func: TextFn) -> ScalarUDF {
        ScalarUDF::from(Self {
            name,
            signature: Signature::uniform(n, vec![DataType::Utf8], Volatility::Immutable),
            func,
        })
    }
}

impl ScalarUDFImpl for TextUdf {
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Utf8)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let len = args.number_rows;
        let owned = string_args(&args.args, len)?;
        let refs: Vec<&StringArray> = owned.iter().map(|a| a.as_ref()).collect();
        let mut out = Vec::with_capacity(len);
        for row in 0..len {
            out.push((self.func)(&refs, row));
        }
        Ok(ColumnarValue::Array(Arc::new(StringArray::from(out))))
    }
}

#[derive(Debug)]
struct IntUdf {
    name: &'static str,
    signature: Signature,
    func: IntFn,
}

impl PartialEq for IntUdf {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}
impl Eq for IntUdf {}
impl std::hash::Hash for IntUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl IntUdf {
    fn new(name: &'static str, n: usize, func: IntFn) -> ScalarUDF {
        ScalarUDF::from(Self {
            name,
            signature: Signature::uniform(n, vec![DataType::Utf8], Volatility::Immutable),
            func,
        })
    }
}

impl ScalarUDFImpl for IntUdf {
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Int64)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let len = args.number_rows;
        let owned = string_args(&args.args, len)?;
        let refs: Vec<&StringArray> = owned.iter().map(|a| a.as_ref()).collect();
        let mut out = Vec::with_capacity(len);
        for row in 0..len {
            out.push((self.func)(&refs, row));
        }
        Ok(ColumnarValue::Array(Arc::new(Int64Array::from(out))))
    }
}

/// ISO-8601 duration (P[nY][nM][nW][nD][T[nH][nM][n[.s]S]]) em segundos inteiros,
/// compatível com `int(aniso8601.parse_duration(d).total_seconds())` do `co001`.
/// Sem alocação por linha: acumula o número diretamente dos caracteres.
fn iso_duration(args: &[&StringArray], row: usize) -> Option<i64> {
    if args[0].is_null(row) {
        return None;
    }
    let s = args[0].value(row).trim();
    let (neg, s) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let s = s.strip_prefix('P')?;
    let (date_part, time_part) = match s.split_once('T') {
        Some((d, t)) => (d, t),
        None => (s, ""),
    };
    let mut total = 0.0_f64;
    let mut num = 0.0_f64;
    let mut digits = 0usize;
    let mut frac = 0.0_f64;
    for c in date_part.chars() {
        if c.is_ascii_digit() {
            digits += 1;
            num = num * 10.0 + (c as u8 - b'0') as f64;
        } else if c == '.' {
            frac = 0.1;
        } else if digits > 0 {
            total += num
                * match c {
                    'Y' => 31_536_000.0,
                    'M' => 2_592_000.0,
                    'W' => 604_800.0,
                    'D' => 86_400.0,
                    _ => return None,
                };
            num = 0.0;
            digits = 0;
            frac = 0.0;
        } else {
            return None;
        }
    }
    if digits > 0 || frac > 0.0 {
        return None;
    }
    num = 0.0;
    digits = 0;
    frac = 0.0;
    for c in time_part.chars() {
        if c.is_ascii_digit() {
            digits += 1;
            if frac > 0.0 {
                num += (c as u8 - b'0') as f64 * frac;
                frac *= 0.1;
            } else {
                num = num * 10.0 + (c as u8 - b'0') as f64;
            }
        } else if c == '.' {
            frac = 0.1;
        } else if digits > 0 {
            total += num
                * match c {
                    'H' => 3600.0,
                    'M' => 60.0,
                    'S' => 1.0,
                    _ => return None,
                };
            num = 0.0;
            digits = 0;
            frac = 0.0;
        } else {
            return None;
        }
    }
    if digits > 0 || frac > 0.0 {
        return None;
    }
    let secs = total as i64;
    Some(if neg { -secs } else { secs })
}

fn nfd(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) {
        return None;
    }
    let s = args[0].value(row);
    if s.is_empty() {
        return None;
    }
    Some(s.nfd().collect())
}

fn strip_accents(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) {
        return None;
    }
    Some(
        args[0]
            .value(row)
            .nfkd()
            .filter(|c| !is_combining_mark(*c))
            .collect(),
    )
}

fn levenshtein(args: &[&StringArray], row: usize) -> Option<i64> {
    if args[0].is_null(row) || args[1].is_null(row) {
        return None;
    }
    let ac: Vec<char> = args[0].value(row).chars().collect();
    let bc: Vec<char> = args[1].value(row).chars().collect();
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut cur = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Some(prev[bc.len()] as i64)
}

fn json_text(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) || args[1].is_null(row) {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(args[0].value(row)).ok()?;
    let key = args[1].value(row);
    match &value {
        serde_json::Value::Object(map) => map.get(key).map(|v| match v {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        }),
        _ => None,
    }
}

/// `tvx_json_path(json, "a.b.c") -> Text`: extrai um campo aninhado de um documento JSON.
fn json_path(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) || args[1].is_null(row) {
        return None;
    }
    let mut value: serde_json::Value = serde_json::from_str(args[0].value(row)).ok()?;
    for key in args[1].value(row).split('.') {
        value = match value {
            serde_json::Value::Object(mut m) => m.remove(key)?,
            serde_json::Value::Array(a) => {
                let i: usize = key.parse().ok()?;
                a.into_iter().nth(i)?
            }
            _ => return None,
        };
    }
    Some(match value {
        serde_json::Value::String(s) => s,
        other => other.to_string(),
    })
}

/// `tvx_json_is_object(json) -> Bool` (como `isinstance(json.loads(v), dict)` em `co036`).
fn json_is_object(args: &[&StringArray], row: usize) -> Option<i64> {
    if args[0].is_null(row) {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(args[0].value(row)).ok()?;
    Some(i64::from(v.is_object()))
}

pub(crate) fn register(ctx: &datafusion::prelude::SessionContext) {
    ctx.register_udf(IntUdf::new("tvx_iso_duration", 1, iso_duration));
    ctx.register_udf(TextUdf::new("tvx_nfd", 1, nfd));
    ctx.register_udf(TextUdf::new("tvx_strip_accents", 1, strip_accents));
    ctx.register_udf(IntUdf::new("tvx_levenshtein", 2, levenshtein));
    ctx.register_udf(TextUdf::new("tvx_json_text", 2, json_text));
    ctx.register_udf(TextUdf::new("tvx_json_path", 2, json_path));
    ctx.register_udf(IntUdf::new("tvx_json_is_object", 1, json_is_object));
}
