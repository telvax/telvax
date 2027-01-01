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
use unicode_normalization::{
    UnicodeNormalization,
    char::{canonical_combining_class, is_combining_mark},
};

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
    #[allow(clippy::new_ret_no_self)]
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
    #[allow(clippy::new_ret_no_self)]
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

/// Fast path: plain `regex::Regex` (DFA) for Unicode classes without backreferences or
/// lookaround; `fancy_regex` is only needed for backreferences/lookaround.
fn needs_fancy(pattern: &str, replacement: &str) -> bool {
    pattern.contains("(?=")
        || pattern.contains("(?!")
        || pattern.contains("(?<=")
        || pattern.contains("(?<!")
        || replacement.contains("$1")
        || replacement.contains("\\1")
}

fn cached_fast_regex(pattern: &str) -> Option<Arc<regex::Regex>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Arc<regex::Regex>>>,
    > = std::sync::OnceLock::new();
    let mut map = CACHE
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(re) = map.get(pattern) {
        return Some(re.clone());
    }
    let re = Arc::new(regex::Regex::new(pattern).ok()?);
    map.insert(pattern.to_string(), re.clone());
    Some(re)
}

/// Compiled stopword alternation cached by the comma-separated word list, so a constant
/// `stopwords` column is compiled once instead of once per row.
fn cached_stopwords(words_csv: &str) -> Option<Arc<regex::Regex>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Arc<regex::Regex>>>,
    > = std::sync::OnceLock::new();
    let mut map = CACHE
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(re) = map.get(words_csv) {
        return Some(re.clone());
    }
    let words: Vec<String> = words_csv
        .split(',')
        .map(|w| {
            let nfd: String = w.chars().nfd().filter(|c| !is_combining_mark(*c)).collect();
            nfd.trim().to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .map(|w| regex::escape(&w))
        .collect();
    if words.is_empty() {
        return None;
    }
    let pattern = format!(r"(?i)\b(?:{})\b", words.join("|"));
    let re = Arc::new(regex::Regex::new(&pattern).ok()?);
    map.insert(words_csv.to_string(), re.clone());
    Some(re)
}

/// Cache compiled regexes across rows (DataFusion calls the UDF once per row).
/// Without this, a 20k-row comment transform compiles the same pattern 20k times.
fn cached_regex(pattern: &str) -> Option<Arc<fancy_regex::Regex>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Arc<fancy_regex::Regex>>>,
    > = std::sync::OnceLock::new();
    let mut map = CACHE
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(re) = map.get(pattern) {
        return Some(re.clone());
    }
    let re = Arc::new(fancy_regex::Regex::new(pattern).ok()?);
    map.insert(pattern.to_string(), re.clone());
    Some(re)
}

/// `tvx_nfd_strip_marks(text) -> Text`: NFD followed by removal of characters with a
/// non-zero canonical combining class, matching Python's
/// `"".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))`
/// (used by co023/co025 before stopword removal). Keeps variation selectors with ccc=0.
fn nfd_strip_marks(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) {
        return None;
    }
    Some(
        args[0]
            .value(row)
            .nfd()
            .filter(|c| canonical_combining_class(*c) == 0)
            .collect(),
    )
}

/// `tvx_regex_replace(text, pattern, replacement) -> Text`: Unicode regex with character
/// classes (`\p{M}`, `\p{P}`, `\p{Sm}`, `\p{ASCII}`) and capture groups (`$1` / `\1`),
/// equivalent to Spark's `regexp_replace` used by co023/co025/co041.
fn regex_replace(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) || args[1].is_null(row) || args[2].is_null(row) {
        return None;
    }
    let pattern = args[1].value(row);
    let replacement = args[2].value(row).replace("\\1", "$1");
    if !needs_fancy(pattern, &replacement) {
        let re = cached_fast_regex(pattern)?;
        return Some(
            re.replace_all(args[0].value(row), replacement.as_str())
                .into_owned(),
        );
    }
    let re = cached_regex(pattern)?;
    Some(
        re.replace_all(args[0].value(row), replacement.as_str())
            .into_owned(),
    )
}

/// `tvx_stopwords_remove(text, words_csv) -> Text`: removes whole-word stopwords from a
/// comma-separated list, matching the `(\bword\b)|...` alternation built by get_stopwords().
fn stopwords_remove(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) || args[1].is_null(row) {
        return None;
    }
    let words_csv = args[1].value(row);
    let Some(re) = cached_stopwords(words_csv) else {
        return Some(args[0].value(row).to_string());
    };
    Some(re.replace_all(args[0].value(row), "").into_owned())
}

/// `tvx_udf_perfis(profile_id, map_json) -> Text`: replaces `dict_perfis.get(x)` on a
/// broadcast DE/PARA map passed as a JSON object, without rdd.collectAsMap().
fn udf_perfis(args: &[&StringArray], row: usize) -> Option<String> {
    if args[0].is_null(row) || args[1].is_null(row) {
        return None;
    }
    let map: serde_json::Value = serde_json::from_str(args[1].value(row)).ok()?;
    match map.get(args[0].value(row))? {
        serde_json::Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

pub(crate) fn register(ctx: &datafusion::prelude::SessionContext) {
    ctx.register_udf(IntUdf::new("tvx_iso_duration", 1, iso_duration));
    ctx.register_udf(TextUdf::new("tvx_nfd", 1, nfd));
    ctx.register_udf(TextUdf::new("tvx_strip_accents", 1, strip_accents));
    ctx.register_udf(IntUdf::new("tvx_levenshtein", 2, levenshtein));
    ctx.register_udf(TextUdf::new("tvx_json_text", 2, json_text));
    ctx.register_udf(TextUdf::new("tvx_json_path", 2, json_path));
    ctx.register_udf(IntUdf::new("tvx_json_is_object", 1, json_is_object));
    ctx.register_udf(TextUdf::new("tvx_regex_replace", 3, regex_replace));
    ctx.register_udf(TextUdf::new("tvx_stopwords_remove", 2, stopwords_remove));
    ctx.register_udf(TextUdf::new("tvx_udf_perfis", 2, udf_perfis));
    ctx.register_udf(TextUdf::new("tvx_nfd_strip_marks", 1, nfd_strip_marks));
}
