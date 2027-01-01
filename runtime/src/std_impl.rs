//! Runtime implementations of the std items declared in `telvax_hir::stdlib`.
//!
//! External services are replaced by deterministic in-process stand-ins (hashed bag-of-words
//! embeddings, an in-memory vector store, a canned LLM) so programs run without network access.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use chrono::{Datelike, Offset, TimeZone, Timelike};

use crate::interp::{Interp, RuntimeError};
use crate::value::{Db, MapKey, MapVal, Native, Query, StructVal, TensorVal, Value};
use telvax_hir::stdlib::EMBEDDING_DIM;
use telvax_hir::{Prim, Ty};

type Res = Result<Value, RuntimeError>;

thread_local! {
    /// The patterns compiled so far on this thread, by source text: an endpoint compiles the same few
    /// on every request. One list per thread, so requests on every core do not queue on a lock.
    static PATTERNS: std::cell::RefCell<Vec<(String, std::rc::Rc<CompiledRegex>)>> =
        const { std::cell::RefCell::new(Vec::new()) };

    // `std.env.set` changes what `std.env.get` sees in this program, not the environment of the
    // process that started it: changing that is unsafe once a server has other threads.
    static ENV_SET: std::cell::RefCell<std::collections::HashMap<Arc<str>, Arc<str>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// How many patterns are kept per thread; the oldest goes first.
const PATTERN_CACHE: usize = 64;

/// O engine rápido `regex` cobre padrões comuns; `fancy-regex` entra só quando o
/// padrão usa backreferences ou lookaround (#698), sem penalizar os demais (#706).
#[derive(Clone)]
pub(crate) enum CompiledRegex {
    Fast(regex::Regex),
    Fancy(fancy_regex::Regex),
}

impl CompiledRegex {
    pub(crate) fn is_match(&self, text: &str) -> Result<bool, String> {
        match self {
            Self::Fast(re) => Ok(re.is_match(text)),
            Self::Fancy(re) => re.is_match(text).map_err(|e| e.to_string()),
        }
    }
    fn find<'a>(&'a self, text: &'a str) -> Result<Option<&'a str>, String> {
        match self {
            Self::Fast(re) => Ok(re.find(text).map(|m| m.as_str())),
            Self::Fancy(re) => re
                .find(text)
                .map(|m| m.map(|m| m.as_str()))
                .map_err(|e| e.to_string()),
        }
    }
    fn find_all<'a>(&'a self, text: &'a str) -> Result<Vec<&'a str>, String> {
        match self {
            Self::Fast(re) => Ok(re.find_iter(text).map(|m| m.as_str()).collect()),
            Self::Fancy(re) => {
                let mut out = Vec::new();
                for m in re.find_iter(text) {
                    out.push(m.map_err(|e| e.to_string())?.as_str());
                }
                Ok(out)
            }
        }
    }
    pub(crate) fn replace_all(&self, text: &str, repl: &str) -> Result<String, String> {
        match self {
            Self::Fast(re) => Ok(re.replace_all(text, repl).into_owned()),
            Self::Fancy(re) => Ok(re.replace_all(text, repl).into_owned()),
        }
    }
}

pub(crate) fn pattern(source: &str) -> Result<std::rc::Rc<CompiledRegex>, RuntimeError> {
    PATTERNS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((_, re)) = cache.iter().find(|(s, _)| s == source) {
            return Ok(re.clone());
        }
        let compiled = match regex::RegexBuilder::new(source).size_limit(1 << 20).build() {
            Ok(re) => CompiledRegex::Fast(re),
            Err(_) => CompiledRegex::Fancy(
                fancy_regex::RegexBuilder::new(source)
                    .delegate_size_limit(1 << 20)
                    .build()
                    .map_err(|e| RuntimeError::new(format!("invalid pattern `{source}`: {e}")))?,
            ),
        };
        let re = std::rc::Rc::new(compiled);
        if cache.len() >= PATTERN_CACHE {
            cache.remove(0);
        }
        cache.push((source.to_string(), re.clone()));
        Ok(re)
    })
}

/// Translate Python-style `\\1` replacement backreferences to Rust `$1`/`${1}`.
pub(crate) fn replacement_py_to_rust(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            out.push_str("${");
            out.push_str(&src[i + 1..j]);
            out.push('}');
            i = j;
        } else if bytes[i] == b'$'
            && !(i + 1 < bytes.len() && (bytes[i + 1].is_ascii_digit() || bytes[i + 1] == b'{'))
        {
            out.push_str("$$");
            i += 1;
        } else {
            out.push(src[i..].chars().next().unwrap());
            i += src[i..].chars().next().unwrap().len_utf8();
        }
    }
    out
}

const HTML_ENTITIES: &[(&str, &str)] = &[
    ("amp", "&"),
    ("lt", "<"),
    ("gt", ">"),
    ("quot", "\""),
    ("apos", "'"),
    ("nbsp", " "),
    ("aacute", "á"),
    ("Aacute", "Á"),
    ("eacute", "é"),
    ("Eacute", "É"),
    ("iacute", "í"),
    ("Iacute", "Í"),
    ("oacute", "ó"),
    ("Oacute", "Ó"),
    ("uacute", "ú"),
    ("Uacute", "Ú"),
    ("atilde", "ã"),
    ("Atilde", "Ã"),
    ("otilde", "õ"),
    ("Otilde", "Õ"),
    ("ccedil", "ç"),
    ("Ccedil", "Ç"),
    ("agrave", "à"),
    ("egrave", "è"),
    ("igrave", "ì"),
    ("ograve", "ò"),
    ("ugrave", "ù"),
    ("acirc", "â"),
    ("ecirc", "ê"),
    ("ocirc", "ô"),
    ("atilde", "ã"),
    ("mdash", "—"),
    ("ndash", "–"),
    ("hellip", "…"),
    ("copy", "©"),
    ("reg", "®"),
    ("laquo", "«"),
    ("raquo", "»"),
    ("lsquo", "‘"),
    ("rsquo", "’"),
    ("ldquo", "“"),
    ("rdquo", "”"),
    ("bull", "•"),
    ("deg", "°"),
];

pub(crate) fn unescape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(semi) = input[i + 1..].find(';')
        {
            let entity = &input[i + 1..i + 1 + semi];
            let decoded = if let Some(num) = entity.strip_prefix('#') {
                let (radix, digits) =
                    if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
                        (16, hex)
                    } else {
                        (10, num)
                    };
                u32::from_str_radix(digits, radix)
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string())
            } else {
                HTML_ENTITIES
                    .iter()
                    .find(|(name, _)| *name == entity)
                    .map(|(_, val)| (*val).to_string())
            };
            if let Some(text) = decoded {
                out.push_str(&text);
                i += semi + 2;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Remove emoji codepoints and their ZWJ/variation/keycap/flag extensions.
pub(crate) fn remove_emoji(input: &str) -> String {
    fn is_emoji(c: char) -> bool {
        let cp = c as u32;
        matches!(cp,
            0x1F000..=0x1FAFF
            | 0x2600..=0x27BF
            | 0x231A..=0x231B
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x25AA..=0x25AB
            | 0x25B6 | 0x25C0
            | 0x25FB..=0x25FE
            | 0x2934..=0x2935
            | 0x2B05..=0x2B07
            | 0x2B1B..=0x2B1C
            | 0x2B50 | 0x2B55
            | 0x3030 | 0x303D
            | 0x3297 | 0x3299
            | 0xFE0F | 0x20E3
        )
    }
    input.chars().filter(|c| !is_emoji(*c)).collect()
}

/// The counters a program makes with `std.metrics.count`, in several tables: a thread uses the one
/// its id picks, so threads that count at the same time rarely meet on the same lock.
const COUNTER_SHARDS: usize = 16;

static COUNTERS: [std::sync::Mutex<std::collections::BTreeMap<String, u64>>; COUNTER_SHARDS] =
    [const { std::sync::Mutex::new(std::collections::BTreeMap::new()) }; COUNTER_SHARDS];

thread_local! {
    static COUNTER_SHARD: usize = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut h);
        h.finish() as usize % COUNTER_SHARDS
    };
}

/// How many different label sets one counter name may have: a label made from user input would
/// otherwise grow the memory without end.
const LABEL_SETS: usize = 1000;

static LABEL_SET_COUNT: std::sync::Mutex<
    std::collections::BTreeMap<String, std::collections::HashSet<String>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Called the first time a thread meets a label set.
fn note_label_set(function: &str, name: &str, key: &str) -> Result<(), RuntimeError> {
    let mut sets = LABEL_SET_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let set = sets.entry(name.to_string()).or_default();
    if !set.contains(key) && set.len() >= LABEL_SETS {
        return err(format!(
            "std.metrics.{function}: `{name}` has {LABEL_SETS} label sets already; a label should not come from user input"
        ));
    }
    set.insert(key.to_string());
    Ok(())
}

/// What a metric name was first used for. A name is a counter or a gauge, not both, because
/// `/metrics` gives each name one `# TYPE`.
static METRIC_KINDS: std::sync::Mutex<std::collections::BTreeMap<String, bool>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The gauges a program sets with `std.metrics.set`, by the name with its labels. A gauge holds the
/// last value set, so there is one table and not one per thread.
static GAUGES: std::sync::Mutex<std::collections::BTreeMap<String, f64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Takes `name` for a gauge (`gauge`) or a counter. Called the first time a thread meets a name.
fn claim_metric(function: &str, name: &str, gauge: bool) -> Result<(), RuntimeError> {
    let mut kinds = METRIC_KINDS.lock().unwrap_or_else(|e| e.into_inner());
    match kinds.get(name) {
        Some(&is_gauge) if is_gauge != gauge => err(format!(
            "std.metrics.{function}: `{name}` is a {}: use `std.metrics.{}`",
            if is_gauge { "gauge" } else { "counter" },
            if is_gauge { "set" } else { "count" },
        )),
        _ => {
            kinds.insert(name.to_string(), gauge);
            Ok(())
        }
    }
}

fn metric_name(s: &str, colon: bool) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || (colon && c == ':'))
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || (colon && c == ':'))
}

/// `name{a="x",b="y"}`, the labels in key order and the values escaped; `name` when there are none.
/// The name is what `/metrics` lists, so it must be one that Prometheus reads.
fn metric_key(
    function: &str,
    noun: &str,
    name: &str,
    labels: &[(MapKey, Value)],
) -> Result<String, RuntimeError> {
    if !metric_name(name, true) {
        return err(format!(
            "std.metrics.{function}: `{name}` is not a {noun} name: use letters, digits, `_` and `:`, and do not start with a digit"
        ));
    }
    let mut parts = Vec::new();
    for (k, v) in labels {
        let (MapKey::Str(k), Value::Str(v)) = (k, v) else {
            return err(format!(
                "std.metrics.{function}: the labels are a `Map[Text, Text]`"
            ));
        };
        if !metric_name(k, false) {
            return err(format!(
                "std.metrics.{function}: `{k}` is not a label name: use letters, digits and `_`, and do not start with a digit"
            ));
        }
        let value = v
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n");
        parts.push(format!("{k}=\"{value}\""));
    }
    if parts.is_empty() {
        return Ok(name.to_string());
    }
    Ok(format!("{name}{{{}}}", parts.join(",")))
}

/// `(name, value)` of every counter made with `std.metrics.count`, by name.
pub fn counters() -> Vec<(String, u64)> {
    let mut total: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for shard in &COUNTERS {
        for (k, v) in shard.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            *total.entry(k.clone()).or_default() += v;
        }
    }
    total.into_iter().collect()
}

/// `(name, value)` of every gauge set with `std.metrics.set`, by name.
pub fn gauges() -> Vec<(String, f64)> {
    GAUGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .collect()
}

/// How `std.log` writes, set by `telvax serve` from the options of the server: JSON or text, and the
/// lowest level that is written (0 debug, 1 info, 2 warn, 3 error).
static LOG_JSON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LOG_LEVEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

const LOG_LEVELS: [&str; 4] = ["debug", "info", "warn", "error"];

/// Sets the format and the lowest level (`0` debug to `3` error) of the lines of `std.log`.
pub fn set_log(json: bool, level: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    LOG_JSON.store(json, Relaxed);
    LOG_LEVEL.store(level.min(3), Relaxed);
}

/// Inside a request, the ids of its trace and the request id join the fields of a log line, unless the program
/// wrote fields of the same name.
fn add_trace_fields(fields: &mut Vec<(String, String)>) {
    let Some(ctx) = crate::trace::current() else {
        return;
    };
    let mut add = |k: &str, v: String| {
        if !fields.iter().any(|(name, _)| name == k) {
            fields.push((k.to_string(), v));
        }
    };
    add("trace_id", ctx.trace_id);
    if let Some(id) = ctx.request_id {
        add("request_id", id);
    }
}

/// One line of `std.log`: `{"ts": .., "level": .., "message": .., fields..}` or `level message key=value`.
/// A field called `ts`, `level` or `message` is left out.
fn log_line(
    json: bool,
    level: &str,
    message: &str,
    fields: &[(String, String)],
    ts: &str,
) -> String {
    let fields = fields
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "ts" | "level" | "message"));
    if json {
        let mut line = serde_json::Map::new();
        line.insert("ts".into(), ts.into());
        line.insert("level".into(), level.into());
        line.insert("message".into(), message.into());
        for (k, v) in fields {
            line.insert(k.clone(), v.clone().into());
        }
        return serde_json::Value::Object(line).to_string();
    }
    let mut line = format!("{level} {message}");
    for (k, v) in fields {
        line.push_str(&format!(" {k}={v}"));
    }
    line
}

/// The files named by `std.fs.embed`, read when the program was built.
static EMBEDDED: std::sync::RwLock<Vec<(String, Arc<str>)>> = std::sync::RwLock::new(Vec::new());

/// Sets the files `std.fs.embed` returns: `(path as written in the program, text)`.
pub fn set_embedded_files(files: Vec<(String, String)>) {
    let files = files.into_iter().map(|(p, t)| (p, Arc::from(t))).collect();
    *EMBEDDED.write().unwrap_or_else(|e| e.into_inner()) = files;
}

static PROGRAM_ARGS: std::sync::RwLock<Vec<String>> = std::sync::RwLock::new(Vec::new());

/// Sets what `std.env.args()` returns: the words after the function name in `telvax run`.
pub fn set_program_args(args: Vec<String>) {
    *PROGRAM_ARGS.write().unwrap_or_else(|e| e.into_inner()) = args;
}

/// The data of an event: a `Text` as it is, any other value as JSON.
fn event_text(v: &Value) -> String {
    match v {
        Value::Str(s) => s.to_string(),
        other => other.to_json().to_string(),
    }
}

/// One server-sent event: an optional `event:` line and one `data:` line per line of text.
fn sse_event(name: Option<&str>, data: &str) -> String {
    let mut out = String::new();
    if let Some(name) = name {
        out.push_str(&format!("event: {}\n", name.replace(['\r', '\n'], " ")));
    }
    for line in data.split('\n') {
        out.push_str(&format!("data: {}\n", line.trim_end_matches('\r')));
    }
    out.push('\n');
    out
}

fn sse_comment(text: &str) -> String {
    let mut out = String::new();
    for line in text.split('\n') {
        out.push_str(&format!(": {}\n", line.trim_end_matches('\r')));
    }
    out.push('\n');
    out
}

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

pub(crate) fn want_str(v: &Value) -> Result<Arc<str>, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        other => err(format!("expected a Text, found {}", other.type_name())),
    }
}

/// A path as `std.path` gives it: with `/` between its parts on every system (Windows reads `/` too), so a program prints
/// and compares the same paths everywhere.
fn portable(path: String) -> String {
    if cfg!(windows) {
        path.replace('\\', "/")
    } else {
        path
    }
}

pub(crate) fn want_vec(v: &Value) -> Result<Vec<Value>, RuntimeError> {
    match v {
        Value::Vec(items) => Ok(items.snapshot()),
        other => err(format!("expected a List, found {}", other.type_name())),
    }
}

/// Float key order: `-0.0 == 0.0`, NaN sorts last, all other pairs by IEEE total order.
fn float_key_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    if a == 0.0 && b == 0.0 {
        return std::cmp::Ordering::Equal;
    }
    a.total_cmp(&b)
}

/// The order of the values a `sort_by_key` or `min_by`/`max_by` can hold. Nulls (`Option::None`)
/// sort last; other kinds cannot be compared.
fn value_cmp(a: &Value, b: &Value) -> Result<std::cmp::Ordering, RuntimeError> {
    use std::cmp::Ordering;
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x.cmp(y)),
        (Value::Float(x), Value::Float(y)) => Ok(float_key_cmp(*x, *y)),
        (Value::Int(x), Value::Float(y)) => Ok(float_key_cmp(*x as f64, *y)),
        (Value::Float(x), Value::Int(y)) => Ok(float_key_cmp(*x, *y as f64)),
        (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
        (Value::Bool(x), Value::Bool(y)) => Ok(x.cmp(y)),
        (Value::Enum(a), Value::Enum(b)) if a.name == "Option" && b.name == "Option" => {
            match (a.fields.first(), b.fields.first()) {
                (None, None) => Ok(Ordering::Equal),
                (None, Some(_)) => Ok(Ordering::Greater),
                (Some(_), None) => Ok(Ordering::Less),
                (Some(x), Some(y)) => value_cmp(x, y),
            }
        }
        (Value::Enum(a), _) if a.name == "Option" && a.variant == "None" => Ok(Ordering::Greater),
        (_, Value::Enum(b)) if b.name == "Option" && b.variant == "None" => Ok(Ordering::Less),
        (Value::Enum(x), Value::Enum(y)) if x.name == y.name => Ok(x.index.cmp(&y.index)),
        _ => err(format!(
            "cannot compare {} against {}: the key must be a number, text, bool, option or enum",
            a.type_name(),
            b.type_name()
        )),
    }
}

fn list_index(v: &Value) -> Result<usize, RuntimeError> {
    let i = want_i64(v)?;
    usize::try_from(i).map_err(|_| RuntimeError::new("a list index is not negative"))
}

/// `std.process.run`: the status and the two streams of another program. The child is polled so a
/// timeout can kill it; without one this waits as long as the child runs.
fn run_process(cmd: &str, args: &[Value], input: Option<&str>, timeout: Option<f64>) -> Res {
    // Allowlist de ferramentas para `telvax serve` (#708): `TELVAX_TOOL_ALLOWLIST` lista
    // os executáveis autorizados, separados por vírgula. Sem a variável, o comportamento
    // anterior (capability `process`) permanece inalterado.
    if let Ok(list) = std::env::var("TELVAX_TOOL_ALLOWLIST") {
        let allowed: Vec<&str> = list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !allowed.contains(&cmd) {
            return err(format!(
                "tool `{cmd}` is not in TELVAX_TOOL_ALLOWLIST ({})",
                allowed.join(", ")
            ));
        }
    }
    let mut command = std::process::Command::new(cmd);
    for a in args {
        command.arg(&*want_str(a)?);
    }
    command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if input.is_some() {
        command.stdin(std::process::Stdio::piped());
    }
    let mut child = command
        .spawn()
        .map_err(|e| RuntimeError::new(format!("cannot run `{cmd}`: {e}")))?;
    if let (Some(text), Some(mut stdin)) = (input, child.stdin.take()) {
        use std::io::Write;
        let _ = stdin.write_all(text.as_bytes());
    }
    // Close stdin even without input, so a child that reads it is not left waiting.
    drop(child.stdin.take());
    let deadline =
        timeout.map(|s| std::time::Instant::now() + std::time::Duration::from_secs_f64(s.max(0.0)));
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return err(format!("`std.process.run` timed out running `{cmd}`"));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => {
                return err(format!("cannot wait for `{cmd}`: {e}"));
            }
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| RuntimeError::new(format!("cannot read the output of `{cmd}`: {e}")))?;
    Ok(Value::Tuple(
        vec![
            Value::Int(output.status.code().unwrap_or(-1) as i64),
            Value::str(String::from_utf8_lossy(&output.stdout).into_owned()),
            Value::str(String::from_utf8_lossy(&output.stderr).into_owned()),
        ]
        .into(),
    ))
}

/// `std.http.client.get(url, headers)`, `head`, `delete`, and `post(url, body, headers)`, `put`: the request goes out
/// and the answer is an `HttpResponse`, whatever its status; only a request that did not get an answer (no
/// connection, a timeout, a bad URL) is an `Err`.
/// `std.http.client.get_batch(urls, headers?)`: bounded parallel GETs with an optional process-wide
/// rate limit (`TELVAX_HTTP_RATE_LIMIT=max/window_seconds`, e.g. `60/60`). Returns one
/// `Result[Text, Text]` per URL, in order.
#[cfg(not(feature = "live"))]
fn http_get_batch(_args: &[Value]) -> Res {
    err("std.http.client is not available in this build (compiled without the `live` feature)")
}

#[cfg(feature = "live")]
fn http_get_batch(args: &[Value]) -> Res {
    let urls: Vec<String> = match &args[0] {
        Value::Vec(v) => v
            .snapshot()
            .iter()
            .map(|x| want_str(x).map(|s| s.to_string()))
            .collect::<Result<_, _>>()?,
        other => return err(format!("expected List[Text], found {}", other.type_name())),
    };
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(Value::Map(m)) = args.get(1) {
        for (k, v) in m.entries() {
            headers.push((k.json_key(), want_str(&v)?.to_string()));
        }
    }
    let limiter = std::env::var("TELVAX_HTTP_RATE_LIMIT")
        .ok()
        .and_then(|spec| {
            let (max, win) = spec.split_once('/')?;
            Some(crate::value::rate_limiter_named(
                "std.http.client",
                max.trim().parse::<usize>().ok()?,
                std::time::Duration::from_secs_f64(win.trim().parse::<f64>().ok()?),
            ))
        });
    let concurrency = std::env::var("TELVAX_HTTP_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 64);
    let out = Arc::new(std::sync::Mutex::new(vec![
        Value::Err(Box::new(Value::str(
            "not run"
        )));
        urls.len()
    ]));
    std::thread::scope(|scope| {
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (urls, headers, limiter, out) = (&urls, &headers, &limiter, &out);
        for _ in 0..concurrency.min(urls.len()) {
            let next = next.clone();
            let out = out.clone();
            scope.spawn(move || {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(url) = urls.get(i) else { break };
                    if let Some(l) = limiter {
                        l.acquire();
                    }
                    let v = match crate::services::http_request("GET", url, headers, None) {
                        Ok(reply) => {
                            let resp = crate::value::HttpResponseVal {
                                status: reply.status,
                                headers: reply.headers,
                                body: std::sync::Arc::new(reply.body),
                            };
                            Value::Ok(Box::new(Value::Native(Native::HttpResponse(Arc::new(
                                resp,
                            )))))
                        }
                        Err(e) => Value::Err(Box::new(Value::str(e))),
                    };
                    out.lock().unwrap_or_else(|e| e.into_inner())[i] = v;
                }
            });
        }
    });
    let out = match Arc::try_unwrap(out) {
        Ok(m) => m.into_inner().unwrap_or_else(|e| e.into_inner()),
        Err(a) => a.lock().unwrap_or_else(|e| e.into_inner()).clone(),
    };
    Ok(Value::Ok(Box::new(Value::vec(out))))
}

fn http_client(path: &str, args: &[Value]) -> Res {
    #[cfg(not(feature = "live"))]
    {
        let _ = (path, args);
        err("std.http.client is not available in this build (compiled without the `live` feature)")
    }
    #[cfg(feature = "live")]
    {
        let method = path
            .rsplit("::")
            .next()
            .unwrap_or("get")
            .to_ascii_uppercase();
        let with_body = method == "POST" || method == "PUT";
        let url = want_str(&args[0])?;
        let (body, headers) = if with_body {
            (
                Some(match &args[1] {
                    Value::Native(Native::Bytes(b)) => b.to_vec(),
                    other => want_str(other)?.as_bytes().to_vec(),
                }),
                args.get(2),
            )
        } else {
            (None, args.get(1))
        };
        let mut sent = Vec::new();
        if let Some(Value::Map(m)) = headers {
            for (k, v) in m.entries() {
                sent.push((k.json_key(), want_str(&v)?.to_string()));
            }
        }
        // The trace goes on to the service called, as a span of its own, unless the program set its own header.
        let ctx = crate::trace::current();
        let mut span_id = None;
        if let Some(ctx) = &ctx
            && !sent
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("traceparent"))
        {
            let (span, header) = ctx.child();
            span_id = Some(span);
            sent.push(("traceparent".into(), header));
        }
        let start = crate::trace::now_unix_nanos();
        let result = crate::services::http_request(&method, &url, &sent, body.as_deref());
        // The call is a span of the request (when one is being answered and spans are exported).
        if let (Some(ctx), Some(span_id)) = (&ctx, span_id) {
            use crate::trace::AttrValue::{Int, Text};
            let mut attributes = vec![
                ("http.request.method".to_string(), Text(method.clone())),
                ("url.full".to_string(), Text(url.to_string())),
            ];
            if let Ok(reply) = &result {
                attributes.push((
                    "http.response.status_code".into(),
                    Int(i64::from(reply.status)),
                ));
            }
            crate::trace::record(crate::trace::Span {
                trace_id: ctx.trace_id.clone(),
                span_id,
                parent_span_id: Some(ctx.span_id.clone()),
                name: method.clone(),
                kind: 3,
                start_unix_nanos: start,
                end_unix_nanos: crate::trace::now_unix_nanos(),
                attributes,
                error: match &result {
                    Err(e) => Some(e.clone()),
                    Ok(r) if r.status >= 500 => Some(format!("HTTP {}", r.status)),
                    Ok(_) => None,
                },
            });
        }
        Ok(match result {
            Ok(reply) => Value::Ok(Box::new(Value::Native(Native::HttpResponse(Arc::new(
                crate::value::HttpResponseVal {
                    status: reply.status,
                    headers: reply
                        .headers
                        .into_iter()
                        .map(|(k, v)| (k.to_ascii_lowercase(), v))
                        .collect(),
                    body: Arc::new(reply.body),
                },
            ))))),
            Err(e) => Value::Err(Box::new(Value::str(e))),
        })
    }
}

/// The messages of a chat: a `List[(Text, Text)]` of a role (`system`, `user` or `assistant`) and a text.
fn want_messages(v: &Value) -> Result<Vec<(String, String)>, RuntimeError> {
    want_vec(v)?
        .iter()
        .map(|m| {
            let Value::Tuple(parts) = m else {
                return err("a message is a `(role, text)` pair, such as (\"user\", \"Hello\")");
            };
            let [role, text] = parts.as_slice() else {
                return err("a message is a `(role, text)` pair, such as (\"user\", \"Hello\")");
            };
            let role = want_str(role)?.to_string();
            if !matches!(role.as_str(), "system" | "user" | "assistant") {
                return err(format!(
                    "`{role}` is not a role of a message; it is \"system\", \"user\" or \"assistant\""
                ));
            }
            Ok((role, want_str(text)?.to_string()))
        })
        .collect()
}

/// The methods of an `OpenAIClient`: `complete`, `chat`, `stream`, and the ones that give a new client with an option.
pub(crate) fn llm_method(
    interp: &Interp,
    client: &Arc<crate::value::LlmVal>,
    name: &str,
    args: &[Value],
) -> Res {
    let with = |change: &dyn Fn(&mut crate::value::LlmVal)| {
        let mut next = crate::value::LlmVal {
            model: client.model.clone(),
            endpoint: client.endpoint.clone(),
            options: client.options.clone(),
        };
        change(&mut next);
        Ok(Value::Native(Native::Llm(Arc::new(next))))
    };
    match name {
        "with_system" => {
            let text = want_str(&args[0])?.to_string();
            with(&|c| c.options.system = Some(text.clone()))
        }
        "temperature" => {
            let t = want_f64(&args[0])?;
            if !(0.0..=2.0).contains(&t) {
                return err(format!("temperature: {t} is not from 0 to 2"));
            }
            with(&|c| c.options.temperature = Some(t))
        }
        "max_tokens" => {
            let n = want_i64(&args[0])?;
            if n < 1 {
                return err(format!("max_tokens: {n} has to be 1 or more"));
            }
            with(&|c| c.options.max_tokens = Some(n))
        }
        "stop" => {
            let words = want_vec(&args[0])?
                .iter()
                .map(|w| want_str(w).map(|s| s.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            with(&|c| c.options.stop = words.clone())
        }
        "with_tools" => {
            let schemas = want_vec(&args[0])?
                .iter()
                .map(|w| {
                    let json = want_str(w)?;
                    serde_json::from_str::<serde_json::Value>(&json)
                        .map_err(|e| RuntimeError::new(format!("invalid tool schema: {e}")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            with(&|c| c.options.tools = schemas.clone())
        }
        "tool_choice" => {
            let choice = want_str(&args[0])?.to_string();
            with(&|c| c.options.tool_choice = Some(choice.clone()))
        }
        "response_format" => {
            let format = serde_json::from_str::<serde_json::Value>(&want_str(&args[0])?)
                .map_err(|e| RuntimeError::new(format!("invalid response_format: {e}")))?;
            with(&|c| c.options.response_format = Some(format.clone()))
        }
        "with_key" => {
            let key = want_str(&args[0])?.to_string();
            with(&|c| {
                if let Some(ep) = &c.endpoint {
                    c.endpoint = Some(Arc::new((ep.0.clone(), key.clone())));
                }
            })
        }
        "with_base_url" => {
            let url = want_str(&args[0])?.to_string();
            with(&|c| {
                if let Some(ep) = &c.endpoint {
                    c.endpoint = Some(Arc::new((url.clone(), ep.1.clone())));
                }
            })
        }
        "complete" => {
            let prompt = want_str(&args[0])?;
            #[cfg(feature = "live")]
            if let Some(ep) = &client.endpoint {
                if ep.1.is_empty() {
                    return err(
                        "no API key: set OPENAI_API_KEY or give one with `client.with_key(key)`",
                    );
                }
                return Ok(Value::str(crate::services::openai_complete(
                    &ep.0,
                    &ep.1,
                    &client.model,
                    &prompt,
                )?));
            }
            #[cfg(not(feature = "live"))]
            if client.endpoint.is_some() {
                return err("live mode is not available in this build");
            }
            let question = prompt
                .lines()
                .rev()
                .find_map(|l| l.strip_prefix("User Question: "))
                .unwrap_or_else(|| prompt.lines().last().unwrap_or(""));
            let context = prompt.lines().filter(|l| !l.is_empty()).count();
            Ok(Value::str(format!(
                "[{} offline stand-in] answer to \"{question}\" from {context} prompt line(s)",
                client.model
            )))
        }
        "chat" | "stream" => {
            let messages = want_messages(&args[0])?;
            if messages.is_empty() {
                return err(format!("{name}: there are no messages"));
            }
            // `stream` hands each piece to the function; an error of the function stops the answer.
            let mut on_delta = |piece: &str| -> Result<(), String> {
                if name == "stream" {
                    interp
                        .apply(&args[1], vec![Value::str(piece)])
                        .map(|_| ())
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            };
            let result = match &client.endpoint {
                #[cfg(feature = "live")]
                Some(ep) if name == "stream" => crate::services::openai_stream(
                    &ep.0,
                    &ep.1,
                    &client.model,
                    &messages,
                    &client.options,
                    &mut on_delta,
                ),
                #[cfg(feature = "live")]
                Some(ep) => crate::services::openai_chat(
                    &ep.0,
                    &ep.1,
                    &client.model,
                    &messages,
                    &client.options,
                ),
                #[cfg(not(feature = "live"))]
                Some(_) => return err("live mode is not available in this build"),
                None => {
                    // The offline stand-in: a fixed answer that quotes the last message of the user, given to `stream`
                    // word by word, so a program and its tests run with no service.
                    let last = messages
                        .iter()
                        .rev()
                        .find(|(r, _)| r == "user")
                        .map_or("", |(_, t)| t.as_str());
                    let text = format!(
                        "[{} offline stand-in] answer to \"{last}\" after {} message(s)",
                        client.model,
                        messages.len()
                    );
                    let mut fail = None;
                    for (i, word) in text.split(' ').enumerate() {
                        let piece = if i == 0 {
                            word.to_string()
                        } else {
                            format!(" {word}")
                        };
                        if let Err(e) = on_delta(&piece) {
                            fail = Some(e);
                            break;
                        }
                    }
                    match fail {
                        Some(e) => Err(crate::value::LlmErrorVal {
                            kind: "bad_request".into(),
                            message: e,
                            retry_after: None,
                        }),
                        None => Ok(crate::value::LlmReplyVal {
                            input_tokens: messages
                                .iter()
                                .map(|(_, t)| t.split_whitespace().count() as i64)
                                .sum(),
                            output_tokens: text.split_whitespace().count() as i64,
                            text,
                            stop_reason: "stop".into(),
                            tool_calls: Vec::new(),
                        }),
                    }
                }
            };
            Ok(match result {
                Ok(r) => Value::Ok(Box::new(Value::Native(Native::LlmReply(Arc::new(r))))),
                Err(e) => Value::Err(Box::new(Value::Native(Native::LlmError(Arc::new(e))))),
            })
        }
        _ => err(format!("OpenAIClient has no method `{name}`")),
    }
}

/// A `Bytes` value.
/// The value of the cookie `name` in the `cookie` headers of a request (`a=1; b=2`), the first one sent, without the
/// double quotes it may be wrapped in (RFC 6265, 4.2).
fn request_cookie(headers: &[(String, String)], name: &str) -> Option<String> {
    headers
        .iter()
        .filter(|(k, _)| k == "cookie")
        .flat_map(|(_, v)| v.split(';'))
        .filter_map(|pair| pair.split_once('='))
        .find(|(k, _)| k.trim() == name)
        .map(|(_, v)| {
            let v = v.trim();
            v.strip_prefix('"')
                .and_then(|x| x.strip_suffix('"'))
                .unwrap_or(v)
                .to_string()
        })
}

/// A `set-cookie` line (RFC 6265, 4.1). The name is a token and the value cookie octets, so a value with spaces, commas,
/// semicolons, quotes or backslashes is an error that says to encode it. A `max_age` below 0 leaves it out (the cookie
/// lasts the session); 0 deletes the cookie. `same_site` is `Strict`, `Lax` or `None`, and `None` needs `secure`.
fn cookie_line(
    name: &str,
    value: &str,
    max_age: i64,
    path: &str,
    http_only: bool,
    secure: bool,
    same_site: &str,
) -> Result<String, RuntimeError> {
    let token = |c: char| c.is_ascii_graphic() && !"()<>@,;:\\\"/[]?={}".contains(c);
    if name.is_empty() || !name.chars().all(token) {
        return err(format!(
            "the cookie name `{name}` is not a token: letters, digits and `!#$%&'*+-.^_`|~` only"
        ));
    }
    let octet = |c: char| c.is_ascii_graphic() && !"\",;\\".contains(c);
    if !value.chars().all(octet) {
        return err(format!(
            "the value of the cookie `{name}` has a space, a comma, a semicolon, a quote or a backslash, or is not ASCII; encode it (`std.encoding.base64`) first"
        ));
    }
    if path.contains(';') || path.chars().any(|c| c.is_control()) {
        return err(format!(
            "the path `{path}` of the cookie `{name}` has a `;` or a control character"
        ));
    }
    let same_site = match same_site {
        "Strict" | "Lax" => same_site,
        "None" if secure => same_site,
        "None" => {
            return err(format!(
                "the cookie `{name}` has SameSite=None, which browsers accept only with `secure`"
            ));
        }
        other => {
            return err(format!(
                "SameSite is `Strict`, `Lax` or `None`, not `{other}`"
            ));
        }
    };
    let mut line = format!("{name}={value}; Path={path}");
    if max_age >= 0 {
        line.push_str(&format!("; Max-Age={max_age}"));
    }
    if http_only {
        line.push_str("; HttpOnly");
    }
    if secure {
        line.push_str("; Secure");
    }
    line.push_str(&format!("; SameSite={same_site}"));
    Ok(line)
}

pub(crate) fn want_bool(v: &Value) -> Result<bool, RuntimeError> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => err(format!("expected a Bool, found {}", other.type_name())),
    }
}

/// A key of a map as text: a `Text` as it is.
fn label_of_key(v: &Value) -> String {
    match v {
        Value::Str(s) => s.to_string(),
        other => other.to_string(),
    }
}

fn bytes_value(data: Vec<u8>) -> Value {
    Value::Native(Native::Bytes(Arc::new(data)))
}

fn want_frame(v: &Value) -> Result<&Arc<crate::value::TableVal>, RuntimeError> {
    match v {
        Value::Frame(t) => Ok(t),
        other => err(format!("expected a Frame, found {}", other.type_name())),
    }
}

fn want_bytes(v: &Value) -> Result<Arc<Vec<u8>>, RuntimeError> {
    match v {
        Value::Native(Native::Bytes(b)) => Ok(b.clone()),
        other => err(format!("expected Bytes, found {}", other.type_name())),
    }
}

/// A `Map[Text, List[Float]]` as named series, in the order of the names.
fn want_series(v: &Value) -> Result<Vec<(String, Vec<f64>)>, RuntimeError> {
    let Value::Map(m) = v else {
        return err(format!("expected a Map of series, found {}", v.type_name()));
    };
    m.entries()
        .into_iter()
        .map(|(k, v)| Ok((k.json_key(), want_f64_list(&v)?)))
        .collect()
}

/// A `List` of numbers as `f64`.
fn want_f64_list(v: &Value) -> Result<Vec<f64>, RuntimeError> {
    want_vec(v)?.iter().map(want_f64).collect()
}

fn want_usize(v: &Value) -> Result<usize, RuntimeError> {
    match v {
        Value::Int(i) if *i >= 0 => Ok(*i as usize),
        other => err(format!("expected a non-negative integer, found {other}")),
    }
}

/// Deterministic embedding: hashed bag of lowercase words, L2-normalised. Texts that share words
/// get a higher cosine similarity, which is enough to exercise retrieval pipelines offline.
pub fn embed_text(text: &str) -> Vec<f32> {
    let dim = EMBEDDING_DIM as usize;
    let mut v = vec![0f32; dim];
    for word in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in word.to_lowercase().bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        let sign = if (h >> 63) & 1 == 0 { 1.0 } else { -1.0 };
        v[(h % dim as u64) as usize] += sign;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

fn tensor(data: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(vec![data.len()], data)))
}

fn status(code: u16, args: &[Value]) -> Res {
    Ok(Value::Status(code, want_str(&args[0])?))
}

/// `std.model.save(value, path)` and the `OnnxModel.save(value, path)` method (RFC 0034) share
/// exactly this implementation: same bytes, same `Result`, same error messages.
pub(crate) fn model_save_value(value: &Value, path: &str) -> Value {
    let written = crate::model::to_bytes(value)
        .and_then(|b| std::fs::write(path, b).map_err(|e| format!("cannot write {path}: {e}")));
    match written {
        Ok(()) => Value::Ok(Box::new(Value::Unit)),
        Err(e) => Value::Err(Box::new(Value::str(e))),
    }
}

#[allow(clippy::collapsible_if)]
pub(crate) fn call_function(
    interp: &Interp,
    path: &str,
    mut args: crate::value::Args,
    result: &Ty,
) -> Res {
    interp.require(path)?;
    if path.starts_with("std::image::") {
        return crate::image::call(path, &args);
    }
    #[cfg(feature = "live")]
    if path.starts_with("std::docker::") {
        return crate::docker::call(path, &args);
    }
    #[cfg(feature = "live")]
    if path.starts_with("std::terraform::") {
        return crate::terraform::call(path, &args);
    }
    #[cfg(feature = "live")]
    if path.starts_with("std::gcp::") {
        return crate::gcp::call(path, &args);
    }
    #[cfg(feature = "live")]
    if path.starts_with("std::infra::") {
        return crate::infra::call(path, &args);
    }
    #[cfg(feature = "live")]
    if path.starts_with("std::oidc::") {
        return crate::oidc::call(path, &args);
    }
    #[cfg(feature = "live")]
    if path.starts_with("std::db::sqlite::") {
        return crate::sqlite::call(path, &args);
    }
    #[cfg(not(feature = "live"))]
    if path.starts_with("std::gcp::") {
        return err("std.gcp needs a build with the `live` feature");
    }
    #[cfg(not(feature = "live"))]
    if path.starts_with("std::oidc::") {
        #[cfg(not(feature = "live"))]
        if path.starts_with("std::infra::") {
            return err("std.infra needs a build with the `live` feature");
        }
        return err("std.oidc needs a build with the `live` feature");
    }
    if path.starts_with("std::ml::GBDT::") {
        return crate::gbdt::call(path, &args, result);
    }
    if path.starts_with("std::ml::") {
        return crate::ml::call(interp, path, &args);
    }
    if path.starts_with("std::autograd::") {
        return crate::autograd::call(interp, path, &args, result);
    }
    if path.starts_with("std::optim::") {
        return crate::optim_v2::call(interp, path, &args, result);
    }
    if path.starts_with("std::nn::") {
        if path.ends_with("::SGD::new") || path.ends_with("::Adam::new") {
            return crate::nn::new_opt(path, &args);
        }
        return crate::nn::call(path, &args, result);
    }
    if let Some(f) = path.strip_prefix("std::onnx::")
        && matches!(f, "ints" | "floats" | "from_tensor")
    {
        return crate::onnx::make(f, &args);
    }
    if path.starts_with("std::onnx::") || path.starts_with("std::tokenize::") {
        return crate::onnx::call(path, &args);
    }
    if path.starts_with("std::sparse::") {
        return crate::sparse::call(path, &args);
    }
    if path.starts_with("std::vecstore::") {
        return crate::vecstore::call(interp, path, &args, result);
    }
    if path == "std::tensor::from_table" {
        return crate::table::to_tensor(&args[0]);
    }
    // Only reached on CPU-only builds: with `gpu` or `cuda`, `tensor::call` routes these to
    // `device_tensor::call` first. Give a named error instead of "not implemented by the runtime".
    #[cfg(not(any(feature = "gpu", feature = "cuda")))]
    if path == "std::tensor::to_device" {
        return err("std.tensor.to_device: no device backend compiled (enable `gpu` or `cuda`)");
    }
    #[cfg(not(any(feature = "gpu", feature = "cuda")))]
    if path == "std::tensor::to_host" {
        return match args.first() {
            Some(v @ Value::Tensor(_)) => Ok(v.clone()),
            Some(other) => err(format!(
                "std.tensor.to_host: expected a Tensor or DeviceTensor, found {}",
                other.type_name()
            )),
            None => err("std.tensor.to_host: expected 1 argument"),
        };
    }
    if path.starts_with("std::tensor::") {
        if path == "std::tensor::to_vec"
            && args.len() == 1
            && let crate::value::Value::Tensor(t) = &args[0]
            && t.half.is_none()
            && *t.dtype() == arrow::datatypes::DataType::Float64
            && std::sync::Arc::strong_count(t) == 1
            && std::sync::Arc::strong_count(&t.array) == 1
            && let crate::value::Value::Tensor(t) =
                std::mem::replace(&mut args[0], crate::value::Value::Unit)
            && let Ok(t) = std::sync::Arc::try_unwrap(t)
        {
            return Ok(crate::value::Value::f64_vec(t.into_f64_vec()));
        }
        if path == "std::tensor::standardize"
            && !args.is_empty()
            && let Some(r) =
                crate::vec_kernel::try_standardize_rows(&args[0], args.get(1), args.get(2))
        {
            return r;
        }
        let out = crate::tensor::call(
            path,
            &mut args,
            result,
            interp.quantization(),
            interp.device(),
        )?;
        crate::autograd::record(&interp.autograd, path, &args, &out)?;
        return Ok(out);
    }
    if path.starts_with("std::table::") {
        return crate::table::call(interp, path, &args, result);
    }
    match path {
        "std::test::assert" => match &args[0] {
            Value::Bool(true) => Ok(Value::Unit),
            _ => err("assertion failed"),
        },
        "std::test::assert_msg" => match &args[0] {
            Value::Bool(true) => Ok(Value::Unit),
            _ => err(want_str(&args[1])?.to_string()),
        },
        "std::test::mock" => {
            let key = interp.mock_key(&args[0])?;
            interp.set_mock(key, args[1].clone());
            Ok(Value::Unit)
        }
        "std::test::calls" => {
            let key = interp.mock_key(&args[0])?;
            match interp.mock_calls(&key) {
                Some(n) => Ok(Value::Int(n)),
                None => err(format!(
                    "`{}` is not mocked: call `std.test.mock` first",
                    key.replace("::", ".")
                )),
            }
        }
        "std::test::reset_mocks" => {
            interp.reset_mocks();
            Ok(Value::Unit)
        }
        "std::test::fail" => err(want_str(&args[0])?.to_string()),
        "std::debug::dbg" => {
            eprintln!("{} = {}", want_str(&args[1])?, args[0]);
            Ok(args[0].clone())
        }
        "std::test::assert_eq" => {
            if args[0].equals(&args[1]) {
                Ok(Value::Unit)
            } else {
                err(format!(
                    "assertion failed: left is `{}`, right is `{}`",
                    args[0], args[1]
                ))
            }
        }
        "std::env::args" => Ok(Value::vec(
            PROGRAM_ARGS
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|a| Value::str(a.clone()))
                .collect(),
        )),
        "std::process::exit" => {
            let code = want_i64(&args[0])?;
            if !(0..=255).contains(&code) {
                return err(format!(
                    "std.process.exit: the code is {code}; it has to be from 0 to 255"
                ));
            }
            use std::io::Write;
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            std::process::exit(code as i32)
        }
        "std::env::live" => Ok(Value::Bool(interp.is_live())),
        "std::env::get" => {
            let name = want_str(&args[0])?;
            Ok(
                match ENV_SET.with(|set| set.borrow().get(&*name).cloned()) {
                    Some(v) => Value::some(Value::str(v)),
                    None => match std::env::var(&*name) {
                        Ok(v) => Value::some(Value::str(v)),
                        Err(_) => Value::none(),
                    },
                },
            )
        }
        "std::env::set" => {
            let name = want_str(&args[0])?;
            let value = want_str(&args[1])?;
            ENV_SET.with(|set| {
                set.borrow_mut().insert(name, value);
            });
            Ok(Value::Unit)
        }
        "std::process::cwd" => {
            let dir = std::env::current_dir().map_err(|e| {
                RuntimeError::new(format!("cannot read the working directory: {e}"))
            })?;
            Ok(Value::str(portable(dir.to_string_lossy().into_owned())))
        }
        "std::process::run" => {
            let cmd = want_str(&args[0])?;
            Ok(Value::Ok(Box::new(run_process(
                &cmd,
                &want_vec(&args[1])?,
                None,
                None,
            )?)))
        }
        "std::process::run_with" => {
            let cmd = want_str(&args[0])?;
            let input = want_str(&args[2])?;
            Ok(Value::Ok(Box::new(run_process(
                &cmd,
                &want_vec(&args[1])?,
                Some(&input),
                Some(want_f64(&args[3])?),
            )?)))
        }
        "std::fs::read" => {
            let path = want_str(&args[0])?;
            Ok(match std::fs::read_to_string(&*path) {
                Ok(text) => Value::Ok(Box::new(Value::str(text))),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot read {path}: {e}")))),
            })
        }
        "std::fs::embed" => {
            let path = want_str(&args[0])?;
            let files = EMBEDDED.read().unwrap_or_else(|e| e.into_inner());
            match files.iter().find(|(p, _)| p.as_str() == &*path) {
                Some((_, text)) => Ok(Value::Str(text.clone())),
                None => err(format!(
                    "std.fs.embed: `{path}` was not included; run the program with the `telvax` command so it is read at build time"
                )),
            }
        }
        "std::fs::write" => {
            let path = want_str(&args[0])?;
            let text = want_str(&args[1])?;
            Ok(match std::fs::write(&*path, &*text) {
                Ok(()) => Value::Ok(Box::new(Value::Unit)),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot write {path}: {e}")))),
            })
        }
        "std::plot::bar" => {
            let labels = want_vec(&args[0])?
                .iter()
                .map(|v| want_str(v).map(|s| s.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let values = want_f64_list(&args[1])?;
            crate::plot::bar(&labels, &values, &want_str(&args[2])?)
                .map(Value::str)
                .or_else(err)
        }
        "std::plot::line" => {
            let (xs, ys) = (want_f64_list(&args[0])?, want_f64_list(&args[1])?);
            crate::plot::line(&xs, &ys, &want_str(&args[2])?)
                .map(Value::str)
                .or_else(err)
        }
        "std::plot::density" => {
            let values = want_f64_list(&args[0])?;
            crate::plot::density(&values, want_i64(&args[1])?, &want_str(&args[2])?)
                .map(Value::str)
                .or_else(err)
        }
        "std::plot::lines" => {
            let xs = want_f64_list(&args[0])?;
            crate::plot::lines(&xs, &want_series(&args[1])?, &want_str(&args[2])?)
                .map(Value::str)
                .or_else(err)
        }
        "std::plot::scatter" => {
            let (xs, ys) = (want_f64_list(&args[0])?, want_f64_list(&args[1])?);
            let groups = want_vec(&args[2])?
                .iter()
                .map(|g| want_str(g).map(|g| g.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            crate::plot::scatter(&xs, &ys, &groups, &want_str(&args[3])?)
                .map(Value::str)
                .or_else(err)
        }
        "std::plot::box" => crate::plot::box_plot(&want_series(&args[0])?, &want_str(&args[1])?)
            .map(Value::str)
            .or_else(err),
        "std::plot::axis_titles" => crate::plot::axis_titles(
            &want_str(&args[0])?,
            &want_str(&args[1])?,
            &want_str(&args[2])?,
        )
        .map(Value::str)
        .or_else(err),
        "std::plot::histogram" => {
            let values = want_f64_list(&args[0])?;
            crate::plot::histogram(&values, want_i64(&args[1])?, &want_str(&args[2])?)
                .map(Value::str)
                .or_else(err)
        }

        "std::path::join" => {
            let (a, b) = (want_str(&args[0])?, want_str(&args[1])?);
            Ok(Value::str(portable(
                std::path::Path::new(&*a)
                    .join(&*b)
                    .to_string_lossy()
                    .into_owned(),
            )))
        }
        "std::path::parent" => {
            let path = want_str(&args[0])?;
            Ok(optional_text(
                std::path::Path::new(&*path)
                    .parent()
                    .map(|p| portable(p.to_string_lossy().into_owned())),
            ))
        }
        "std::path::file_name" => {
            let path = want_str(&args[0])?;
            Ok(optional_text(
                std::path::Path::new(&*path)
                    .file_name()
                    .map(|p| p.to_string_lossy().into_owned()),
            ))
        }
        "std::path::extension" => {
            let path = want_str(&args[0])?;
            Ok(optional_text(
                std::path::Path::new(&*path)
                    .extension()
                    .map(|p| p.to_string_lossy().into_owned()),
            ))
        }
        "std::path::relative" => {
            let (path, base) = (want_str(&args[0])?, want_str(&args[1])?);
            Ok(optional_text(
                std::path::Path::new(&*path)
                    .strip_prefix(&*base)
                    .ok()
                    .map(|p| portable(p.to_string_lossy().into_owned())),
            ))
        }
        "std::http::client::get_batch" | "std::http::get_batch" => http_get_batch(&args),
        "std::http::get"
        | "std::http::post"
        | "std::http::client::get"
        | "std::http::client::head"
        | "std::http::client::delete"
        | "std::http::client::post"
        | "std::http::client::put" => http_client(path, &args),
        "std::fs::read_bytes" => {
            let path = want_str(&args[0])?;
            Ok(match std::fs::read(&*path) {
                Ok(data) => Value::Ok(Box::new(bytes_value(data))),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot read {path}: {e}")))),
            })
        }
        "std::fs::write_bytes" => {
            let path = want_str(&args[0])?;
            let data = want_bytes(&args[1])?;
            Ok(match std::fs::write(&*path, &*data) {
                Ok(()) => Value::Ok(Box::new(Value::Unit)),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot write {path}: {e}")))),
            })
        }
        "std::bytes::from_text" => Ok(bytes_value(want_str(&args[0])?.as_bytes().to_vec())),
        "std::bytes::from_floats" => Ok(bytes_value(
            crate::bytes::from_floats(&args[0]).map_err(RuntimeError::new)?,
        )),
        "std::encoding::hex" => Ok(Value::str(crate::bytes::hex_encode(&want_bytes(&args[0])?))),
        "std::encoding::base64" => Ok(Value::str(crate::bytes::base64_encode(&want_bytes(
            &args[0],
        )?))),
        "std::encoding::from_hex" => Ok(match crate::bytes::hex_decode(&want_str(&args[0])?) {
            Ok(b) => Value::Ok(Box::new(bytes_value(b))),
            Err(e) => Value::Err(Box::new(Value::str(e))),
        }),
        "std::encoding::from_base64" => {
            Ok(match crate::bytes::base64_decode(&want_str(&args[0])?) {
                Ok(b) => Value::Ok(Box::new(bytes_value(b))),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::crypto::sha256" => Ok(bytes_value(crate::bytes::sha256(&want_bytes(&args[0])?))),
        "std::crypto::hmac_sha256" => Ok(bytes_value(crate::bytes::hmac_sha256(
            &want_bytes(&args[0])?,
            &want_bytes(&args[1])?,
        ))),
        #[cfg(feature = "live")]
        "std::crypto::rsa_sign_jwt" => {
            let result = (|| -> Result<String, String> {
                use base64::Engine;
                use ring::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
                let pem = want_str(&args[0]).map_err(|e| e.to_string())?;
                let header = want_str(&args[1]).map_err(|e| e.to_string())?;
                let claims = want_str(&args[2]).map_err(|e| e.to_string())?;
                let body: String = pem.lines().filter(|l| !l.starts_with("-----")).collect();
                let der = base64::engine::general_purpose::STANDARD
                    .decode(body)
                    .map_err(|e| format!("invalid private_key PEM: {e}"))?;
                let key = RsaKeyPair::from_pkcs8(&der)
                    .map_err(|e| format!("invalid RSA private key: {e}"))?;
                let enc =
                    |s: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(s.as_bytes());
                let signing_input = format!("{}.{}", enc(&header), enc(&claims));
                let mut sig = vec![0u8; key.public().modulus_len()];
                key.sign(
                    &RSA_PKCS1_SHA256,
                    &ring::rand::SystemRandom::new(),
                    signing_input.as_bytes(),
                    &mut sig,
                )
                .map_err(|_| "cannot sign the JWT".to_string())?;
                Ok(format!(
                    "{signing_input}.{}",
                    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&sig)
                ))
            })();
            Ok(match result {
                Ok(jwt) => Value::Ok(Box::new(Value::str(jwt))),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::fs::create_dir" => {
            let path = want_str(&args[0])?;
            Ok(match std::fs::create_dir_all(&*path) {
                Ok(()) => Value::Ok(Box::new(Value::Unit)),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot create {path}: {e}")))),
            })
        }
        "std::fs::remove" => {
            let path = want_str(&args[0])?;
            let target = std::path::Path::new(&*path);
            let removed = match std::fs::symlink_metadata(target) {
                Ok(meta) if meta.is_dir() => std::fs::remove_dir(target),
                Ok(_) => std::fs::remove_file(target),
                Err(e) => Err(e),
            };
            Ok(match removed {
                Ok(()) => Value::Ok(Box::new(Value::Unit)),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot remove {path}: {e}")))),
            })
        }
        "std::fs::copy" => {
            let from = want_str(&args[0])?;
            let to = want_str(&args[1])?;
            Ok(match std::fs::copy(&*from, &*to) {
                Ok(_) => Value::Ok(Box::new(Value::Unit)),
                Err(e) => Value::Err(Box::new(Value::str(format!(
                    "cannot copy {from} to {to}: {e}"
                )))),
            })
        }
        "std::fs::list_dir" => {
            let path = want_str(&args[0])?;
            Ok(match list_dir(&path) {
                Ok(names) => Value::Ok(Box::new(Value::vec(
                    names.into_iter().map(Value::str).collect(),
                ))),
                Err(e) => Value::Err(Box::new(Value::str(format!("cannot read {path}: {e}")))),
            })
        }
        "std::fs::walk" => {
            let path = want_str(&args[0])?;
            let mut files = Vec::new();
            Ok(
                match walk_dir(std::path::Path::new(&*path), &path, &mut files) {
                    Ok(()) => {
                        files.sort();
                        Value::Ok(Box::new(Value::vec(
                            files.into_iter().map(Value::str).collect(),
                        )))
                    }
                    Err(e) => Value::Err(Box::new(Value::str(format!("cannot read {path}: {e}")))),
                },
            )
        }
        "std::log::debug" | "std::log::info" | "std::log::warn" | "std::log::error" => {
            use std::sync::atomic::Ordering::Relaxed;
            let name = path.trim_start_matches("std::log::");
            let level = LOG_LEVELS.iter().position(|l| *l == name).unwrap_or(1);
            let message = want_str(&args[0])?;
            let mut fields = Vec::new();
            if let Some(Value::Map(m)) = args.get(1) {
                for (k, v) in m.entries() {
                    let (MapKey::Str(k), Value::Str(v)) = (k, v) else {
                        return err("std.log: the fields are a `Map[Text, Text]`");
                    };
                    fields.push((k.to_string(), v.to_string()));
                }
            }
            add_trace_fields(&mut fields);
            if level as u8 >= LOG_LEVEL.load(Relaxed) {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                let ts = chrono::DateTime::from_timestamp(now.as_secs() as i64, now.subsec_nanos())
                    .map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Millis, true))
                    .unwrap_or_default();
                eprintln!(
                    "{}",
                    log_line(LOG_JSON.load(Relaxed), name, &message, &fields, &ts)
                );
            }
            Ok(Value::Unit)
        }
        "std::metrics::auc"
        | "std::metrics::rank_sum"
        | "std::metrics::f1"
        | "std::metrics::log_loss" => crate::metrics::call(path, &args),
        "std::metrics::count" => {
            let name = want_str(&args[0])?;
            let (labels, by) = match (args.get(1), args.get(2)) {
                (Some(Value::Map(m)), by) => (Some(m), by),
                (by, None) => (None, by),
                _ => return err("std.metrics.count: expected labels, then `by`"),
            };
            let by = match by {
                Some(v) => u64::try_from(want_i64(v)?)
                    .or_else(|_| err("std.metrics.count: `by` cannot be negative"))?,
                None => 1,
            };
            let key = match labels {
                Some(m) => metric_key("count", "counter", &name, &m.entries())?,
                None => metric_key("count", "counter", &name, &[])?,
            };
            let shard = COUNTER_SHARD.with(|s| *s);
            let mut counters = COUNTERS[shard].lock().unwrap_or_else(|e| e.into_inner());
            match counters.get_mut(&key) {
                Some(n) => *n = n.saturating_add(by),
                None => {
                    claim_metric("count", &name, false)?;
                    if key.contains('{') {
                        note_label_set("count", &name, &key)?;
                    }
                    counters.insert(key, by);
                }
            }
            Ok(Value::Unit)
        }
        "std::metrics::set" => {
            let name = want_str(&args[0])?;
            let value = want_f64(&args[1])?;
            let key = match args.get(2) {
                Some(Value::Map(m)) => metric_key("set", "gauge", &name, &m.entries())?,
                Some(_) => return err("std.metrics.set: the labels are a `Map[Text, Text]`"),
                None => metric_key("set", "gauge", &name, &[])?,
            };
            let mut gauges = GAUGES.lock().unwrap_or_else(|e| e.into_inner());
            if !gauges.contains_key(&key) {
                claim_metric("set", &name, true)?;
                if key.contains('{') {
                    note_label_set("set", &name, &key)?;
                }
            }
            gauges.insert(key, value);
            Ok(Value::Unit)
        }
        "std::fs::exists" => Ok(Value::Bool(
            std::path::Path::new(&*want_str(&args[0])?).exists(),
        )),
        "std::fs::rename" => {
            let (from, to) = (want_str(&args[0])?, want_str(&args[1])?);
            Ok(fs_result(
                std::fs::rename(&*from, &*to),
                format!("cannot rename {from} to {to}"),
                |()| Value::Unit,
            ))
        }
        "std::fs::size" => {
            let path = want_str(&args[0])?;
            Ok(fs_result(
                std::fs::metadata(&*path),
                format!("cannot read {path}"),
                |m| Value::Int(i64::try_from(m.len()).unwrap_or(i64::MAX)),
            ))
        }
        "std::fs::modified" => {
            let path = want_str(&args[0])?;
            Ok(fs_result(
                std::fs::metadata(&*path).and_then(|m| m.modified()),
                format!("cannot read {path}"),
                |t| {
                    Value::Float(
                        t.duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs_f64(),
                    )
                },
            ))
        }
        "std::fs::is_dir" => Ok(Value::Bool(
            std::fs::metadata(&*want_str(&args[0])?)
                .map(|m| m.is_dir())
                .unwrap_or(false),
        )),
        "std::fs::permissions" => {
            let path = want_str(&args[0])?;
            Ok(fs_result(
                std::fs::metadata(&*path).map(|m| m.permissions()),
                format!("cannot read {path}"),
                |p| Value::str(permissions_text(&p)),
            ))
        }
        "std::fs::temp_dir" | "std::fs::temp_file" => {
            let is_file = path.ends_with("temp_file");
            let made = fresh_temp_dir().map(|dir| {
                if is_file {
                    let file = dir.join("data");
                    std::fs::write(&file, "").map(|()| file)
                } else {
                    Ok(dir)
                }
            });
            Ok(match made {
                Ok(Ok(path)) => Value::Ok(Box::new(Value::str(portable(
                    path.to_string_lossy().into_owned(),
                )))),
                Ok(Err(e)) | Err(e) => Value::Err(Box::new(Value::str(format!(
                    "cannot make a temporary path: {e}"
                )))),
            })
        }
        "std::fs::read_lines" => {
            let path = want_str(&args[0])?;
            Ok(fs_result(
                std::fs::read_to_string(&*path),
                format!("cannot read {path}"),
                |text| Value::vec(text.lines().map(Value::str).collect()),
            ))
        }
        "std::fs::append" => {
            use std::io::Write;
            let path = want_str(&args[0])?;
            let text = want_str(&args[1])?;
            Ok(fs_result(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&*path)
                    .and_then(|mut f| f.write_all(text.as_bytes())),
                format!("cannot append to {path}"),
                |()| Value::Unit,
            ))
        }
        "std::fs::glob" => {
            let pattern = want_str(&args[0])?;
            let base = glob_base(&pattern);
            let mut found = Vec::new();
            match glob_walk(
                &base,
                &portable(base.to_string_lossy().into_owned()),
                &mut found,
            ) {
                Ok(()) => {
                    let pat: Vec<char> = portable(pattern.to_string()).chars().collect();
                    found.retain(|p| glob_match(&pat, &p.chars().collect::<Vec<_>>()));
                    found.sort();
                    Ok(Value::Ok(Box::new(Value::vec(
                        found.into_iter().map(Value::str).collect(),
                    ))))
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    Ok(Value::Ok(Box::new(Value::vec(Vec::new()))))
                }
                Err(e) => Ok(Value::Err(Box::new(Value::str(format!(
                    "cannot match {pattern}: {e}"
                ))))),
            }
        }
        "std::path::absolute" => {
            let path = want_str(&args[0])?;
            let given = std::path::Path::new(&*path);
            let full = if given.is_absolute() {
                given.to_path_buf()
            } else {
                std::env::current_dir().unwrap_or_default().join(given)
            };
            Ok(Value::str(portable(
                normalize_path(&full).to_string_lossy().into_owned(),
            )))
        }
        "std::path::normalize" => {
            let path = want_str(&args[0])?;
            Ok(Value::str(portable(
                normalize_path(std::path::Path::new(&*path))
                    .to_string_lossy()
                    .into_owned(),
            )))
        }
        "std::path::is_absolute" => Ok(Value::Bool(
            std::path::Path::new(&*want_str(&args[0])?).is_absolute(),
        )),
        "std::path::stem" => {
            let path = want_str(&args[0])?;
            Ok(optional_text(
                std::path::Path::new(&*path)
                    .file_stem()
                    .map(|p| p.to_string_lossy().into_owned()),
            ))
        }
        "std::path::with_extension" => {
            let (path, ext) = (want_str(&args[0])?, want_str(&args[1])?);
            Ok(Value::str(portable(
                std::path::Path::new(&*path)
                    .with_extension(&*ext)
                    .to_string_lossy()
                    .into_owned(),
            )))
        }
        "std::json::stringify" => {
            let json = args[0].to_json();
            let indent = match args.get(1) {
                Some(n) => want_i64(n)?,
                None => 0,
            };
            if indent <= 0 {
                return Ok(Value::str(json.to_string()));
            }
            // serde_json indents by two spaces a level and escapes every new line inside a string, so the
            // spaces that begin a line are all structure: scale them to the width asked for (at most 16).
            let width = indent.min(16) as usize;
            let pretty = serde_json::to_string_pretty(&json)
                .map_err(|e| RuntimeError::new(format!("std.json.stringify: {e}")))?;
            let lines: Vec<String> = pretty
                .lines()
                .map(|line| {
                    let rest = line.trim_start_matches(' ');
                    let levels = (line.len() - rest.len()) / 2;
                    format!("{}{rest}", " ".repeat(levels * width))
                })
                .collect();
            Ok(Value::str(lines.join("\n")))
        }
        "std::frame::to_json" => {
            let t = want_frame(&args[0])?;
            let path = want_str(&args[1])?;
            crate::native_table::frame_to_json(t, &path)?;
            Ok(Value::Unit)
        }
        "std::frame::columns" => Ok(Value::vec(
            want_frame(&args[0])?
                .batch()?
                .schema()
                .fields()
                .iter()
                .map(|f| Value::str(f.name().clone()))
                .collect(),
        )),
        "std::frame::read_csv" => {
            let path = want_str(&args[0])?;
            let columns = if args.len() > 1 {
                let mut names = Vec::new();
                for v in want_vec(&args[1])? {
                    names.push(want_str(&v)?.to_string());
                }
                Some(names)
            } else {
                None
            };
            Ok(
                match crate::table::frame_read_csv(&path, columns.as_deref()) {
                    Ok(batch) => Value::Ok(Box::new(Value::Frame(Arc::new(
                        crate::value::TableVal::new(String::new(), batch),
                    )))),
                    Err(e) => Value::Err(Box::new(Value::str(e.to_string()))),
                },
            )
        }
        "std::frame::from_image_dir" => {
            let path = want_str(&args[0])?;
            let classes = if args.len() > 1 {
                let mut names = Vec::new();
                for v in want_vec(&args[1])? {
                    names.push(want_str(&v)?.to_string());
                }
                Some(names)
            } else {
                None
            };
            let limit = if args.len() > 2 {
                let n = want_i64(&args[2])?;
                if n < 0 {
                    return Ok(Value::Err(Box::new(Value::str(
                        "std.frame.from_image_dir: limit is 0 for all files or a positive number per class",
                    ))));
                }
                n as usize
            } else {
                0
            };
            Ok(
                match crate::table::frame_from_image_dir(&path, classes.as_deref(), limit) {
                    Ok(batch) => Value::Ok(Box::new(Value::Frame(Arc::new(
                        crate::value::TableVal::new(String::new(), batch),
                    )))),
                    Err(e) => Value::Err(Box::new(Value::str(e.to_string()))),
                },
            )
        }
        "std::frame::rows" => {
            let t = want_frame(&args[0])?;
            let rows = t.to_json();
            Ok(Value::vec(
                rows.as_array()
                    .map(|a| {
                        a.iter()
                            .map(|j| Value::Native(Native::Json(Arc::new(j.clone()))))
                            .collect()
                    })
                    .unwrap_or_default(),
            ))
        }
        "std::frame::column" => {
            let t = want_frame(&args[0])?;
            let name = want_str(&args[1])?;
            let schema = t.batch()?.schema();
            let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            let Some(idx) = names.iter().position(|n| *n == &*name) else {
                return Err(RuntimeError::new(format!(
                    "the frame has no column `{name}`; its columns are {}",
                    names.join(", ")
                )));
            };
            let rows = t.to_json();
            Ok(Value::vec(
                rows.as_array()
                    .map(|a| {
                        a.iter()
                            .map(|r| {
                                let cell = r
                                    .get(names[idx])
                                    .cloned()
                                    .unwrap_or(serde_json::Value::Null);
                                Value::Native(Native::Json(Arc::new(cell)))
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            ))
        }
        "std::model::save" => {
            let path = want_str(&args[1])?;
            Ok(model_save_value(&args[0], &path))
        }
        "std::model::to_bytes" => Ok(match crate::model::to_bytes(&args[0]) {
            Ok(b) => Value::Ok(Box::new(bytes_value(b))),
            Err(e) => Value::Err(Box::new(Value::str(e))),
        }),
        "std::model::load" | "std::model::from_bytes" => {
            let Ty::Result(target, _) = result else {
                return err(format!(
                    "`{}` needs its result type",
                    path.replace("::", ".")
                ));
            };
            let bytes = if path == "std::model::load" {
                let file = want_str(&args[0])?;
                std::fs::read(&*file).map_err(|e| format!("cannot read {file}: {e}"))
            } else {
                Ok(want_bytes(&args[0])?.to_vec())
            };
            Ok(
                match bytes.and_then(|b| crate::model::from_bytes(interp, &b, target)) {
                    Ok(v) => Value::Ok(Box::new(v)),
                    Err(e) => Value::Err(Box::new(Value::str(e))),
                },
            )
        }
        "std::model::describe" => {
            let file = want_str(&args[0])?;
            let described = std::fs::read(&*file)
                .map_err(|e| format!("cannot read {file}: {e}"))
                .and_then(|b| crate::model::describe(&b));
            Ok(match described {
                Ok(t) => Value::Ok(Box::new(Value::str(t))),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::model::load_safetensors" => {
            let path = want_str(&args[0])?;
            Ok(match crate::safetensors_hf::load_safetensors(&path) {
                Ok(tensors) => {
                    Value::Ok(Box::new(crate::safetensors_hf::tensor_map_value(&tensors)))
                }
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::model::load_sharded" => {
            let dir = want_str(&args[0])?;
            Ok(match crate::safetensors_hf::load_sharded(&dir) {
                Ok(tensors) => {
                    Value::Ok(Box::new(crate::safetensors_hf::tensor_map_value(&tensors)))
                }
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::transformer::load" => {
            let dir = want_str(&args[0])?;
            let strict = match args.get(1) {
                Some(v) => want_bool(v)?,
                None => false,
            };
            Ok(match crate::transformer::load_from_dir(&dir, strict) {
                Ok(m) => Value::Ok(Box::new(Value::Native(Native::CausalLM(Arc::new(m))))),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::transformer::KVCache::new" => {
            let config = match &args[0] {
                Value::Native(Native::TransformerConfig(c)) => Arc::clone(c),
                other => {
                    return err(format!(
                        "KVCache.new: config must be a Config, found {}",
                        other.type_name()
                    ));
                }
            };
            let batch = want_usize(&args[1])?;
            let max_len = want_usize(&args[2])?;
            let dtype = want_str(&args[3])?;
            Ok(
                match crate::transformer::KVCache::new((*config).clone(), batch, max_len, &dtype) {
                    Ok(c) => Value::Native(Native::KVCache(Arc::new(c))),
                    Err(e) => return err(e),
                },
            )
        }
        "std::transformer::forward" => crate::transformer::forward(&args),
        "std::transformer::generate" => crate::transformer::generate(&args),
        "std::transformer::Config::from_file" => {
            let path = want_str(&args[0])?;
            Ok(match crate::transformer::Config::from_file(&path) {
                Ok(c) => Value::Ok(Box::new(Value::Native(Native::TransformerConfig(
                    Arc::new(c),
                )))),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        // ---- RFC 0053 (LoRA / QLoRA / SFT data) and RFC 0054 (checkpoints / eval) ----
        "std::quantization::quantize_nf4" => crate::quantization::quantize_nf4_value(&args),
        "std::quantization::dequantize_nf4" => crate::quantization::dequantize_nf4_value(&args),
        "std::quantization::quantized_matmul" => crate::quantization::quantized_matmul_value(&args),
        "std::quantization::quantize_model_nf4" => {
            let Value::Native(Native::CausalLM(m)) = &args[0] else {
                return err("std.quantization.quantize_model_nf4: expected CausalLM");
            };
            let dtype = match args.get(1) {
                None => "bf16".to_string(),
                Some(Value::Str(s)) => s.to_string(),
                _ => return err("std.quantization.quantize_model_nf4: compute_dtype must be Text"),
            };
            let block = match args.get(2) {
                None => 64,
                Some(Value::Int(n)) if *n > 0 => *n as usize,
                _ => {
                    return err(
                        "std.quantization.quantize_model_nf4: block_size must be positive Int",
                    );
                }
            };
            let dq = match args.get(3) {
                None => true,
                Some(Value::Bool(b)) => *b,
                _ => return err("std.quantization.quantize_model_nf4: double_quant must be Bool"),
            };
            Ok(
                match crate::transformer::quantize_model_nf4(m, &dtype, block, dq) {
                    Ok(q) => Value::Ok(Box::new(Value::Native(Native::CausalLM(Arc::new(q))))),
                    Err(e) => Value::Err(Box::new(Value::str(e))),
                },
            )
        }
        "std::lora::Options::new" => crate::lora::options_new(&args),
        "std::lora::wrap" => Ok(match crate::lora::wrap_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::lora::params" => crate::lora::params_value(&args),
        "std::lora::set_eval" => crate::lora::set_eval_value(&args),
        "std::lora::merge" => Ok(match crate::lora::merge_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::lora::unmerge" => Ok(match crate::lora::unmerge_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::lora::merged_model" => Ok(match crate::lora::merged_model_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::lora::save_adapter" | "std::lora::load_adapter" | "std::lora::save_merged" => {
            let dir = want_str(&args[1])?;
            let m = crate::lora::want_lora(&args[0])?;
            let res = match path {
                "std::lora::save_adapter" => {
                    crate::lora::save_adapter(&m.read().unwrap_or_else(|e| e.into_inner()), &dir)
                        .map(|_| Value::Unit)
                }
                "std::lora::load_adapter" => crate::lora::load_adapter(
                    &mut m.write().unwrap_or_else(|e| e.into_inner()),
                    &dir,
                )
                .map(|_| Value::Unit),
                _ => crate::lora::save_merged(&m.read().unwrap_or_else(|e| e.into_inner()), &dir)
                    .map(|_| Value::Unit),
            };
            Ok(match res {
                Ok(v) => Value::Ok(Box::new(v)),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::lora::sft_loss" => crate::lora::sft_loss_value(&args),
        "std::lora::Trainer::new" => crate::lora::trainer_new(&args),
        "std::lora::train_step" => Ok(match crate::lora::train_step_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::optim::AdamW::new" => crate::optim::adamw_new(&args),
        "std::optim::CosineSchedule::new" => crate::optim::cosine_schedule_new(&args),
        "std::optim::accumulate" => crate::optim::accumulate_new(&args),
        "std::data::load_jsonl" => crate::data::load_jsonl_value(&args),
        "std::data::load_parquet" => crate::data::load_parquet_value(&args),
        "std::data::encode_sft" => crate::data::encode_sft_value(&args),
        "std::data::batches" => crate::data::batches_value(&args),
        "std::checkpoint::State::new" => crate::checkpoint::state_new(&args),
        "std::checkpoint::save" => Ok(match crate::checkpoint::save_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::checkpoint::load" => Ok(match crate::checkpoint::load_value(&args) {
            Ok(v) => Value::Ok(Box::new(v)),
            Err(e) => Value::Err(Box::new(Value::str(e.message))),
        }),
        "std::eval::perplexity" => crate::eval::perplexity_value(&args),
        "std::eval::exact_match" => crate::eval::exact_match_value(&args),
        "std::eval::latency" => crate::eval::latency_value(&args),
        "std::json::parse" => {
            let Ty::Result(target, _) = result else {
                return err("`std.json.parse` needs its result type");
            };
            let text = want_str(&args[0])?;
            let parsed = serde_json::from_str::<serde_json::Value>(&text)
                .map_err(|e| format!("not valid JSON: {e}"))
                .and_then(|json| interp.value_from_json(target, &json));
            Ok(match parsed {
                Ok(v) => Value::Ok(Box::new(v)),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::text::clean_whitespace" => Ok(Value::str(
            want_str(&args[0])?
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
        )),
        "std::text::trim" => Ok(Value::str(want_str(&args[0])?.trim())),
        "std::text::lowercase" => Ok(Value::str(want_str(&args[0])?.to_lowercase())),
        "std::text::uppercase" => Ok(Value::str(want_str(&args[0])?.to_uppercase())),
        "std::text::truncate" => {
            let n = want_usize(&args[1])?;
            Ok(Value::str(
                want_str(&args[0])?.chars().take(n).collect::<String>(),
            ))
        }
        "std::text::normalize" => {
            use unicode_normalization::UnicodeNormalization;
            let text = want_str(&args[0])?;
            let form = want_str(&args[1])?;
            Ok(Value::str(match &*form {
                "NFC" => text.nfc().collect::<String>(),
                "NFD" => text.nfd().collect::<String>(),
                "NFKC" => text.nfkc().collect::<String>(),
                "NFKD" => text.nfkd().collect::<String>(),
                other => {
                    return err(format!(
                        "unknown normalization form `{other}`: write \"NFC\", \"NFD\", \"NFKC\" or \"NFKD\""
                    ));
                }
            }))
        }
        "std::text::strip_accents" => {
            use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
            Ok(Value::str(
                want_str(&args[0])?
                    .nfd()
                    .filter(|c| !is_combining_mark(*c))
                    .collect::<String>(),
            ))
        }
        "std::text::unescape_html" => Ok(Value::str(unescape_html(&want_str(&args[0])?))),
        "std::text::remove_emoji" => Ok(Value::str(remove_emoji(&want_str(&args[0])?))),
        "std::text::matches" => {
            let re = pattern(&want_str(&args[1])?)?;
            let hit = re
                .is_match(&want_str(&args[0])?)
                .map_err(|e| RuntimeError::new(format!("regex execution failed: {e}")))?;
            Ok(Value::Bool(hit))
        }
        "std::text::find" => {
            let re = pattern(&want_str(&args[1])?)?;
            let text = want_str(&args[0])?;
            let found = re
                .find(&text)
                .map_err(|e| RuntimeError::new(format!("regex execution failed: {e}")))?;
            Ok(found.map_or_else(Value::none, |m| Value::some(Value::str(m))))
        }
        "std::text::find_all" => {
            let re = pattern(&want_str(&args[1])?)?;
            let text = want_str(&args[0])?;
            let found = re
                .find_all(&text)
                .map_err(|e| RuntimeError::new(format!("regex execution failed: {e}")))?;
            Ok(Value::vec(found.into_iter().map(Value::str).collect()))
        }
        "std::text::replace_all" => {
            let re = pattern(&want_str(&args[1])?)?;
            let text = want_str(&args[0])?;
            let repl = replacement_py_to_rust(&want_str(&args[2])?);
            let out = re
                .replace_all(&text, repl.as_str())
                .map_err(|e| RuntimeError::new(format!("regex execution failed: {e}")))?;
            Ok(Value::str(out))
        }
        "std::text::to_int" => {
            let text = want_str(&args[0])?;
            Ok(Value::option(
                text.trim().parse::<i64>().ok().map(Value::Int),
            ))
        }
        "std::text::to_float" => {
            let text = want_str(&args[0])?;
            Ok(Value::option(
                text.trim().parse::<f64>().ok().map(Value::Float),
            ))
        }
        "std::text::remove_chars" => {
            let text = want_str(&args[0])?;
            let drop = want_str(&args[1])?;
            Ok(Value::str(
                text.chars()
                    .filter(|c| !drop.contains(*c))
                    .collect::<String>(),
            ))
        }
        "std::text::split" => {
            let s = want_str(&args[0])?;
            let sep = want_str(&args[1])?;
            if sep.is_empty() {
                return err("`split` separator must not be empty");
            }
            Ok(Value::vec(s.split(&*sep).map(Value::str).collect()))
        }
        "std::string::join" | "std::text::join" => {
            let items = want_vec(&args[0])?;
            let sep = want_str(&args[1])?;
            Ok(Value::str(
                items
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(&sep),
            ))
        }
        "std::iter::map" => {
            let f = args[1].clone();
            if let Some(res) = crate::vec_kernel::try_map(interp, &mut args[0], &f) {
                return res;
            }
            let items = want_vec(&args[0])?;
            let out = items
                .iter()
                .map(|v| interp.apply(&args[1], vec![v.clone()]))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Value::vec(out))
        }
        "std::dist::map" => dist_map(interp, &args),
        "std::iter::filter" => {
            let items = want_vec(&args[0])?;
            let mut out = Vec::new();
            for v in items.iter() {
                match interp.apply(&args[1], vec![v.clone()])? {
                    Value::Bool(true) => out.push(v.clone()),
                    Value::Bool(false) => {}
                    other => {
                        return err(format!("filter predicate returned {}", other.type_name()));
                    }
                }
            }
            Ok(Value::vec(out))
        }
        "std::iter::take" => {
            let n = want_usize(&args[1])?;
            Ok(Value::vec(
                want_vec(&args[0])?.iter().take(n).cloned().collect(),
            ))
        }
        "std::task::gather" => {
            let tasks = want_vec(&args[0])?;
            if let Some(bad) = tasks.iter().find(|t| !matches!(t, Value::Task(_))) {
                return err(format!(
                    "`std.task.gather` needs tasks, found {}",
                    bad.type_name()
                ));
            }
            Ok(Value::Task(Arc::new(crate::value::TaskVal::Gather(tasks))))
        }
        "std::task::sleep" => Ok(Value::Task(Arc::new(crate::value::TaskVal::Sleep(
            want_usize(&args[0])? as u64,
        )))),
        "std::task::run" => interp.run_task_value(&args[0]),
        "std::task::spawn" => interp.spawn_task(&args[0], args.get(1)),
        "std::time::sleep" => {
            std::thread::sleep(std::time::Duration::from_millis(
                want_usize(&args[0])? as u64
            ));
            Ok(Value::Unit)
        }
        "std::http::client::HttpResponse::new" => {
            let status = want_i64(&args[0])?;
            let status = u16::try_from(status)
                .ok()
                .filter(|s| (100..=599).contains(s))
                .ok_or_else(|| {
                    RuntimeError::new(format!(
                        "HttpResponse.new: the status is {status}; it is from 100 to 599"
                    ))
                })?;
            let body = match &args[1] {
                Value::Str(s) => Arc::new(s.as_bytes().to_vec()),
                other => want_bytes(other)?,
            };
            let mut headers: Vec<(String, String)> = match &args[2] {
                Value::Map(m) => m
                    .entries()
                    .into_iter()
                    .map(|(k, v)| {
                        (
                            label_of_key(&k.to_value()).to_lowercase(),
                            match v {
                                Value::Str(s) => s.to_string(),
                                other => other.to_string(),
                            },
                        )
                    })
                    .collect(),
                other => {
                    return err(format!(
                        "HttpResponse.new: the headers are a Map, found {}",
                        other.type_name()
                    ));
                }
            };
            headers.sort();
            Ok(Value::Native(Native::HttpResponse(Arc::new(
                crate::value::HttpResponseVal {
                    status,
                    headers,
                    body,
                },
            ))))
        }
        "std::random::Generator::new" => Ok(Value::Native(Native::Generator(Arc::new(
            crate::value::GeneratorVal::new(want_i64(&args[0])?),
        )))),
        "std::random::uuid" => {
            let mut b = [0u8; 16];
            random_fill(&mut b)?;
            b[6] = (b[6] & 0x0f) | 0x40;
            b[8] = (b[8] & 0x3f) | 0x80;
            Ok(Value::str(
                b.iter().map(|x| format!("{x:02x}")).collect::<String>(),
            ))
        }
        "std::random::int" => {
            let (low, high) = (want_i64(&args[0])?, want_i64(&args[1])?);
            if low > high {
                return err(format!(
                    "std.random.int: low ({low}) is above high ({high})"
                ));
            }
            let span = (i128::from(high) - i128::from(low) + 1) as u128;
            // Draws that fall in the incomplete last block are thrown away, so every number is as likely.
            let limit = u128::from(u64::MAX) + 1;
            let zone = limit - limit % span;
            loop {
                let mut b = [0u8; 8];
                random_fill(&mut b)?;
                let x = u128::from(u64::from_le_bytes(b));
                if x < zone || span > limit {
                    return Ok(Value::Int((i128::from(low) + (x % span) as i128) as i64));
                }
            }
        }
        "std::rate::limit_global" => {
            let name = want_str(&args[0])?;
            let max = want_i64(&args[1])?;
            let window = match &args[2] {
                Value::Int(n) => *n as f64,
                Value::Float(x) => *x,
                other => {
                    return err(format!(
                        "expected window seconds, found {}",
                        other.type_name()
                    ));
                }
            };
            if max <= 0 || window <= 0.0 || !window.is_finite() {
                return err("std.rate.limit_global: `max` and `window_seconds` must be above 0");
            }
            Ok(Value::Native(Native::RateLimiter(
                crate::value::rate_limiter_named(
                    &name,
                    usize::try_from(max).unwrap_or(usize::MAX),
                    std::time::Duration::from_secs_f64(window.min(31_536_000_000.0)),
                ),
            )))
        }
        "std::time::sleep_until" => {
            let target = match &args[0] {
                Value::Int(n) => *n as f64,
                Value::Float(x) => *x,
                other => {
                    return err(format!(
                        "expected epoch seconds, found {}",
                        other.type_name()
                    ));
                }
            };
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64();
            if target > now {
                std::thread::sleep(std::time::Duration::from_secs_f64(target - now));
            }
            Ok(Value::Unit)
        }
        "std::rate::new" => {
            let max = want_i64(&args[0])?;
            let window = match &args[1] {
                Value::Int(n) => *n as f64,
                Value::Float(x) => *x,
                other => {
                    return err(format!(
                        "expected the window in seconds, found {}",
                        other.type_name()
                    ));
                }
            };
            if max <= 0 || window <= 0.0 || !window.is_finite() {
                return err("std.rate.new: `max` and `window_seconds` must be above 0");
            }
            Ok(Value::Native(Native::RateLimiter(Arc::new(
                crate::value::RateLimiterVal::new(
                    usize::try_from(max).unwrap_or(usize::MAX),
                    std::time::Duration::from_secs_f64(window.min(31_536_000_000.0)),
                ),
            ))))
        }
        "std::rate::acquire" | "std::rate::available" => {
            let Value::Native(Native::RateLimiter(l)) = &args[0] else {
                return err(format!(
                    "expected a RateLimiter from `std.rate.new`, found {}",
                    args[0].type_name()
                ));
            };
            if path == "std::rate::acquire" {
                l.acquire();
                Ok(Value::Unit)
            } else {
                Ok(Value::Int(l.available() as i64))
            }
        }
        "std::cache::new" => {
            let max = want_i64(&args[0])?;
            let ttl = match &args[1] {
                Value::Int(n) => *n as f64,
                Value::Float(x) => *x,
                other => {
                    return err(format!(
                        "expected the ttl in seconds, found {}",
                        other.type_name()
                    ));
                }
            };
            if max <= 0 || ttl <= 0.0 || !ttl.is_finite() {
                return err("std.cache.new: `max` and `ttl_seconds` must be above 0");
            }
            Ok(Value::Native(Native::Cache(Arc::new(
                crate::value::CacheVal::new(
                    usize::try_from(max).unwrap_or(usize::MAX),
                    std::time::Duration::from_secs_f64(ttl.min(31_536_000_000.0)),
                ),
            ))))
        }
        "std::time::weekday" | "std::time::hour" | "std::time::epoch" | "std::time::year"
        | "std::time::month" | "std::time::day" | "std::time::minute" | "std::time::second" => {
            let seconds = time_seconds(&args[0])?;
            let days = (seconds / 86_400.0).floor();
            Ok(match path {
                "std::time::epoch" => Value::Float(seconds),
                // 1970-01-01 was a Thursday; Monday is 0.
                "std::time::weekday" => Value::Int((days as i64 + 3).rem_euclid(7)),
                _ => {
                    let moment = chrono::DateTime::from_timestamp(seconds.floor() as i64, 0)
                        .ok_or_else(|| {
                            RuntimeError::new(format!(
                                "{seconds} is outside the times that can be written"
                            ))
                        })?;
                    Value::Int(match path {
                        "std::time::year" => i64::from(moment.year()),
                        "std::time::month" => i64::from(moment.month()),
                        "std::time::day" => i64::from(moment.day()),
                        "std::time::minute" => i64::from(moment.minute()),
                        "std::time::second" => i64::from(moment.second()),
                        _ => i64::from(moment.hour()),
                    })
                }
            })
        }
        "std::time::date" => {
            let (y, m, d) = (
                want_i64(&args[0])?,
                want_i64(&args[1])?,
                want_i64(&args[2])?,
            );
            let (Ok(y), Ok(m), Ok(d)) = (i32::try_from(y), u32::try_from(m), u32::try_from(d))
            else {
                return err(
                    "std.time.date: the year, month and day must be whole numbers in range",
                );
            };
            let Some(date) = chrono::NaiveDate::from_ymd_opt(y, m, d) else {
                return err(format!("std.time.date: {y}-{m}-{d} is not a date"));
            };
            Ok(Value::str(date.format("%Y-%m-%d").to_string()))
        }
        "std::time::datetime" => {
            let v: Vec<i64> = args.iter().map(want_i64).collect::<Result<_, _>>()?;
            let [y, m, d, h, mi, s] = v.as_slice() else {
                unreachable!("the checker takes six arguments")
            };
            let Some(date) = chrono::NaiveDate::from_ymd_opt(*y as i32, *m as u32, *d as u32)
            else {
                return err(format!("std.time.datetime: {y}-{m}-{d} is not a date"));
            };
            let Some(time) = chrono::NaiveTime::from_hms_opt(*h as u32, *mi as u32, *s as u32)
            else {
                return err(format!(
                    "std.time.datetime: {h}:{mi}:{s} is not a time of day"
                ));
            };
            Ok(Value::str(
                date.and_time(time)
                    .and_utc()
                    .format("%Y-%m-%dT%H:%M:%SZ")
                    .to_string(),
            ))
        }
        "std::time::add_days" => {
            let days = want_i64(&args[1])?;
            match &args[0] {
                Value::Str(s) if s.len() == 10 => {
                    let date = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                        .map_err(|e| RuntimeError::new(format!("`{s}` is not a Date: {e}")))?;
                    let next = date
                        .checked_add_signed(chrono::Duration::days(days))
                        .ok_or_else(|| RuntimeError::new("this date is out of range"))?;
                    Ok(Value::str(next.format("%Y-%m-%d").to_string()))
                }
                Value::Str(s) => {
                    let micros = crate::table::parse_timestamp(s)? + days * 86_400_000_000;
                    let moment = chrono::DateTime::from_timestamp_micros(micros)
                        .ok_or_else(|| RuntimeError::new("this time is out of range"))?;
                    Ok(Value::str(
                        moment.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true),
                    ))
                }
                other => Ok(Value::Float(want_f64(other)? + days as f64 * 86_400.0)),
            }
        }
        "std::time::duration" => {
            let seconds = want_f64(&args[0])?;
            if !seconds.is_finite() {
                return err("std.time.duration: the length must be a finite number of seconds");
            }
            Ok(Value::Native(Native::Duration(seconds)))
        }
        "std::time::add" | "std::time::sub" => {
            let sign = if path == "std::time::sub" { -1.0 } else { 1.0 };
            let delta = want_duration(&args[1])? * sign;
            if !delta.is_finite() {
                return err("std.time: the shifted time is out of range");
            }
            let micros = (delta * 1e6).round();
            if !micros.is_finite() || micros.abs() > i64::MAX as f64 / 1000.0 {
                return err("std.time: the shifted time is out of range");
            }
            let whole = micros as i64;
            let shift = chrono::Duration::new(
                whole.div_euclid(1_000_000),
                whole.rem_euclid(1_000_000) as u32 * 1_000,
            )
            .ok_or_else(|| RuntimeError::new("std.time: the shifted time is out of range"))?;
            match &args[0] {
                Value::Str(s) if s.len() == 10 => {
                    let date = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                        .map_err(|e| RuntimeError::new(format!("`{s}` is not a Date: {e}")))?;
                    let next = date
                        .and_hms_opt(0, 0, 0)
                        .expect("midnight is a time of day")
                        .and_utc()
                        .checked_add_signed(shift)
                        .ok_or_else(|| RuntimeError::new("this date is out of range"))?;
                    Ok(Value::str(next.format("%Y-%m-%d").to_string()))
                }
                Value::Str(s) => {
                    let micros = crate::table::parse_timestamp(s)?;
                    let next = chrono::DateTime::from_timestamp_micros(micros)
                        .ok_or_else(|| RuntimeError::new("this time is out of range"))?
                        .checked_add_signed(shift)
                        .ok_or_else(|| RuntimeError::new("this time is out of range"))?;
                    Ok(Value::str(
                        next.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true),
                    ))
                }
                other => Ok(Value::Float(want_f64(other)? + delta)),
            }
        }
        "std::time::duration_add" | "std::time::duration_sub" => {
            let a = want_duration(&args[0])?;
            let b = want_duration(&args[1])?;
            let seconds = if path == "std::time::duration_sub" {
                a - b
            } else {
                a + b
            };
            if !seconds.is_finite() {
                return err("std.time: the combined duration is out of range");
            }
            Ok(Value::Native(Native::Duration(seconds)))
        }
        "std::time::zone_offset" => {
            let tz = time_zone(&want_str(&args[1])?)?;
            let t = time_seconds(&args[0])?;
            let moment =
                chrono::DateTime::from_timestamp(t.floor() as i64, 0).ok_or_else(|| {
                    RuntimeError::new(format!("{t} is outside the times that can be written"))
                })?;
            let offset = moment.with_timezone(&tz).offset().fix().local_minus_utc();
            Ok(Value::Ok(Box::new(Value::Float(f64::from(offset)))))
        }
        "std::time::in_zone" => {
            let tz = time_zone(&want_str(&args[1])?)?;
            let t = time_seconds(&args[0])?;
            let moment =
                chrono::DateTime::from_timestamp(t.floor() as i64, 0).ok_or_else(|| {
                    RuntimeError::new(format!("{t} is outside the times that can be written"))
                })?;
            Ok(Value::Ok(Box::new(Value::str(
                moment.with_timezone(&tz).to_rfc3339(),
            ))))
        }
        "std::time::from_zone" => {
            let tz = time_zone(&want_str(&args[1])?)?;
            let text = want_str(&args[0])?;
            let parsed = chrono::DateTime::parse_from_rfc3339(&text)
                .map_err(|e| RuntimeError::new(format!("`{text}` is not an RFC 3339 time: {e}")))?;
            Ok(match time_from_local(parsed.naive_local(), tz) {
                Ok(t) => Value::Ok(Box::new(Value::Float(t))),
                Err(e) => Value::Err(Box::new(Value::str(e.to_string()))),
            })
        }
        "std::time::add_days_in_zone" => {
            let tz = time_zone(&want_str(&args[2])?)?;
            let t = time_seconds(&args[0])?;
            let days = want_i64(&args[1])?;
            let local = time_local(t, tz)?;
            let Some(next) = local.checked_add_signed(chrono::Duration::days(days)) else {
                return err("this time is out of range");
            };
            Ok(match time_from_local(next, tz) {
                Ok(t) => Value::Ok(Box::new(Value::Float(t))),
                Err(e) => Value::Err(Box::new(Value::str(e.to_string()))),
            })
        }
        "std::time::format" => {
            let (t, pattern) = (want_f64(&args[0])?, want_str(&args[1])?);
            time_format(t, &pattern).map(Value::str).or_else(err)
        }
        "std::time::parse" => {
            let (text, pattern) = (want_str(&args[0])?, want_str(&args[1])?);
            Ok(match time_parse(&text, &pattern) {
                Ok(t) => Value::Ok(Box::new(Value::Float(t))),
                Err(e) => Value::Err(Box::new(Value::str(e))),
            })
        }
        "std::time::now" => Ok(Value::Float(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64()),
        )),
        "std::map::from_entries" => {
            let mut entries = Vec::new();
            for item in want_vec(&args[0])? {
                let Value::Tuple(pair) = &item else {
                    return err("a Map is built from (key, value) pairs");
                };
                let [k, v] = pair.as_slice() else {
                    return err("a Map is built from (key, value) pairs");
                };
                entries.push((MapKey::from_value(k).map_err(RuntimeError::new)?, v.clone()));
            }
            Ok(Value::map(entries))
        }
        "std::iter::slice" => {
            let items = want_vec(&args[0])?;
            let (from, to) = slice_bounds(items.len(), &args[1], &args[2])?;
            Ok(Value::vec(items[from..to].to_vec()))
        }
        "std::iter::concat" => {
            if let (Value::Vec(a), Value::Vec(b)) = (&args[0], &args[1]) {
                let rhs = b.snapshot();
                if crate::value::VecVal::try_append_in_place(a, &rhs) {
                    return Ok(Value::Vec(a.clone()));
                }
            }
            let mut items = want_vec(&args[0])?;
            items.extend(want_vec(&args[1])?);
            Ok(Value::vec(items))
        }
        "std::iter::range" => {
            let (start, end) = match args.as_slice() {
                [end] => (0, want_i64(end)?),
                [start, end] => (want_i64(start)?, want_i64(end)?),
                _ => return err("`range` takes one or two integers"),
            };
            Ok(Value::i64_range(start, end))
        }
        // `len(x)` works on every kind of collection, whatever the declared type.
        "std::iter::len" => {
            let n = match &args[0] {
                Value::Vec(v) => v.len(),
                Value::Str(s) => s.len(),
                Value::Map(m) => m.len(),
                Value::Set(s) => s.len(),
                Value::Tuple(items) => items.len(),
                Value::Table(t) => t.rows(),
                Value::LazyTable(t) => crate::table::lazy_len(interp, t)?,
                Value::Tensor(t) => t.shape.iter().product::<usize>(),
                Value::Struct(s) => s.fields.len(),
                Value::Enum(e) => e.fields.len(),
                other => return err(format!("`{}` has no length", other.type_name())),
            };
            Ok(Value::Int(n as i64))
        }
        "std::string::slice" | "std::text::slice" => {
            let chars: Vec<char> = want_str(&args[0])?.chars().collect();
            let (from, to) = slice_bounds(chars.len(), &args[1], &args[2])?;
            Ok(Value::str(chars[from..to].iter().collect::<String>()))
        }
        "std::string::repeat" | "std::text::repeat" => {
            let n = want_i64(&args[1])?;
            if n < 0 {
                return err("a Text is repeated a number of times that is not negative");
            }
            Ok(Value::str(want_str(&args[0])?.repeat(n as usize)))
        }
        "std::text::to_text" => Ok(match &args[0] {
            // The common case for `str(number)` when assembling reports: avoid the general
            // `show` writer and the `TypeEnv` it needs, while keeping identical output.
            Value::Str(s) => Value::Str(s.clone()),
            Value::Float(x) => {
                let mut s = String::with_capacity(24);
                crate::show::write_float(&mut s, *x);
                Value::str(s)
            }
            Value::Int(i) => Value::str(i.to_string()),
            Value::Bool(b) => Value::str(if *b { "True" } else { "False" }),
            other => Value::str(other.to_string()),
        }),
        "std::text::format" => Ok(Value::str(format_value(
            &args[0],
            &args[0].to_string(),
            &want_str(&args[1])?,
        )?)),
        "std::math::pow" => math_pow(&args[0], &args[1]),
        "std::math::floor_div" => math_floor_div(&args[0], &args[1]),
        "std::math::abs" => match &args[0] {
            Value::Int(i) => i
                .checked_abs()
                .map(Value::Int)
                .ok_or_else(|| RuntimeError::new("integer overflow")),
            Value::Float(x) => Ok(Value::Float(x.abs())),
            other => err(format!("`abs` needs a number, found {}", other.type_name())),
        },
        "std::math::min" | "std::math::max" => {
            let want_max = path.ends_with("max");
            let ordering = match (&args[0], &args[1]) {
                (Value::Int(a), Value::Int(b)) => a.cmp(b),
                (Value::Str(a), Value::Str(b)) => a.cmp(b),
                (a, b) => want_f64(a)?
                    .partial_cmp(&want_f64(b)?)
                    .unwrap_or(std::cmp::Ordering::Equal),
            };
            let first = (ordering == std::cmp::Ordering::Less) != want_max;
            let pick = if ordering == std::cmp::Ordering::Equal || first {
                &args[0]
            } else {
                &args[1]
            };
            // Two numbers of different kinds compare as floats and give a float.
            Ok(match (&args[0], &args[1], pick) {
                (Value::Int(_), Value::Float(_), Value::Int(i)) => Value::Float(*i as f64),
                (Value::Float(_), Value::Int(_), Value::Int(i)) => Value::Float(*i as f64),
                _ => pick.clone(),
            })
        }
        "std::math::sqrt" => Ok(Value::Float(want_f64(&args[0])?.sqrt())),
        "std::math::ln" => Ok(Value::Float(want_f64(&args[0])?.ln())),
        "std::math::log2" => Ok(Value::Float(want_f64(&args[0])?.log2())),
        "std::math::log10" => Ok(Value::Float(want_f64(&args[0])?.log10())),
        "std::math::exp" => Ok(Value::Float(want_f64(&args[0])?.exp())),
        "std::math::sin" => Ok(Value::Float(want_f64(&args[0])?.sin())),
        "std::math::cos" => Ok(Value::Float(want_f64(&args[0])?.cos())),
        "std::math::tan" => Ok(Value::Float(want_f64(&args[0])?.tan())),
        "std::math::atan2" => Ok(Value::Float(want_f64(&args[0])?.atan2(want_f64(&args[1])?))),
        "std::math::asin" => Ok(Value::Float(want_f64(&args[0])?.asin())),
        "std::math::acos" => Ok(Value::Float(want_f64(&args[0])?.acos())),
        "std::math::atan" => Ok(Value::Float(want_f64(&args[0])?.atan())),
        "std::math::sinh" => Ok(Value::Float(want_f64(&args[0])?.sinh())),
        "std::math::cosh" => Ok(Value::Float(want_f64(&args[0])?.cosh())),
        "std::math::tanh" => Ok(Value::Float(want_f64(&args[0])?.tanh())),
        "std::math::cbrt" => Ok(Value::Float(want_f64(&args[0])?.cbrt())),
        "std::math::hypot" => Ok(Value::Float(want_f64(&args[0])?.hypot(want_f64(&args[1])?))),
        "std::math::clamp" => math_clamp_value(&args[0], &args[1], &args[2]),
        "std::math::sign" => math_sign(&args[0]),
        "std::math::gcd" => math_gcd(&args[0], &args[1]),
        "std::math::lcm" => math_lcm(&args[0], &args[1]),
        "std::math::factorial" => math_factorial(&args[0]),
        "std::math::binom" => math_binom(&args[0], &args[1]),
        "std::math::is_nan" => Ok(Value::Bool(want_f64(&args[0])?.is_nan())),
        "std::math::is_inf" => Ok(Value::Bool(want_f64(&args[0])?.is_infinite())),
        "std::math::pi" => Ok(Value::Float(std::f64::consts::PI)),
        "std::math::e" => Ok(Value::Float(std::f64::consts::E)),
        "std::math::tau" => Ok(Value::Float(std::f64::consts::TAU)),
        "std::math::inf" => Ok(Value::Float(f64::INFINITY)),
        "std::math::nan" => Ok(Value::Float(f64::NAN)),
        "std::math::ln_gamma" => Ok(Value::Float(ln_gamma(want_f64(&args[0])?))),
        "std::math::digamma" => Ok(Value::Float(digamma(want_f64(&args[0])?))),
        "std::math::floor" => Ok(Value::Float(want_f64(&args[0])?.floor())),
        "std::math::ceil" => Ok(Value::Float(want_f64(&args[0])?.ceil())),
        "std::math::round" => Ok(Value::Float(want_f64(&args[0])?.round())),
        "std::math::round_to" => Ok(Value::Float(crate::bytes::round_decimals(
            want_f64(&args[0])?,
            want_i64(&args[1])?,
        ))),
        "std::math::to_float" => Ok(Value::Float(want_f64(&args[0])?)),
        "std::math::to_int" => match &args[0] {
            Value::Int(i) => Ok(Value::Int(*i)),
            Value::Float(x) if x.is_finite() => Ok(Value::Int(*x as i64)),
            other => err(format!("cannot turn {other} into an Int")),
        },
        p if p.starts_with("std::math::checked_") => {
            int_math(path, &args, result, IntMode::Checked)
        }
        p if p.starts_with("std::math::wrapping_") => {
            int_math(path, &args, result, IntMode::Wrapping)
        }
        p if p.starts_with("std::math::saturating_") => {
            int_math(path, &args, result, IntMode::Saturating)
        }
        // `{}` is an empty map, or an empty set when the annotation says `Set[T]`.
        "std::map::new" => Ok(if matches!(result, Ty::Set(_)) {
            Value::set(Vec::new())
        } else {
            Value::map(Vec::new())
        }),
        "std::set::new" => Ok(Value::set(Vec::new())),
        "std::set::from_items" => {
            let set = crate::value::SetVal::default();
            let Value::Vec(items) = &args[0] else {
                return err("from_items needs a List of items");
            };
            items
                .with_slice(|slice| set.insert_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::set_from_val(set))
        }
        "std::set::insert" | "std::set::remove" => {
            let s = want_set(&args[0])?;
            if path == "std::set::insert" {
                s.insert_value(arg(&args, 1)?).map_err(RuntimeError::new)?;
            } else {
                s.remove(&MapKey::from_value(arg(&args, 1)?).map_err(RuntimeError::new)?);
            }
            Ok(Value::Set(s.clone()))
        }
        "std::set::contains" => Ok(Value::Bool(
            want_set(&args[0])?
                .contains_value(arg(&args, 1)?)
                .map_err(RuntimeError::new)?,
        )),
        "std::set::insert_all" => {
            let s = want_set(&args[0])?;
            let Value::Vec(items) = &args[1] else {
                return err("insert_all needs a List of items");
            };
            items
                .with_slice(|slice| s.insert_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::Set(s.clone()))
        }
        "std::set::contains_all" => {
            let s = want_set(&args[0])?;
            let Value::Vec(items) = &args[1] else {
                return err("contains_all needs a List of items");
            };
            let found = items
                .with_slice(|slice| s.contains_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::vec(found.into_iter().map(Value::Bool).collect()))
        }
        "std::set::count_present" => {
            let s = want_set(&args[0])?;
            let Value::Vec(items) = &args[1] else {
                return err("count_present needs a List of items");
            };
            let found = items
                .with_slice(|slice| s.count_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::Int(found as i64))
        }
        "std::set::len" => Ok(Value::Int(want_set(&args[0])?.len() as i64)),
        "std::set::is_empty" => Ok(Value::Bool(want_set(&args[0])?.is_empty())),
        "std::set::to_list" => {
            let s = want_set(&args[0])?;
            Ok(Value::vec(s.items().iter().map(MapKey::to_value).collect()))
        }
        "std::set::union" => Ok(Value::set_from_val(
            want_set(&args[0])?.union(want_set(&args[1])?),
        )),
        "std::set::intersection" => Ok(Value::set_from_val(
            want_set(&args[0])?.intersection(want_set(&args[1])?),
        )),
        "std::set::difference" => Ok(Value::set_from_val(
            want_set(&args[0])?.difference(want_set(&args[1])?),
        )),
        "std::set::is_subset" => Ok(Value::Bool(
            want_set(&args[0])?.is_subset(want_set(&args[1])?),
        )),
        "std::iter::any" | "std::iter::all" | "std::iter::find" => {
            let items = want_vec(&args[0])?;
            let which = path.rsplit("::").next().unwrap_or("");
            for v in items.iter() {
                let hit = match interp.apply(&args[1], vec![v.clone()])? {
                    Value::Bool(b) => b,
                    other => {
                        return err(format!("{which} predicate returned {}", other.type_name()));
                    }
                };
                match (which, hit) {
                    ("any", true) => return Ok(Value::Bool(true)),
                    ("all", false) => return Ok(Value::Bool(false)),
                    ("find", true) => return Ok(Value::some(v.clone())),
                    _ => {}
                }
            }
            Ok(match which {
                "any" => Value::Bool(false),
                "all" => Value::Bool(true),
                _ => Value::none(),
            })
        }
        "std::iter::for_each" => {
            for v in want_vec(&args[0])?.iter() {
                interp.apply(&args[1], vec![v.clone()])?;
            }
            Ok(Value::Unit)
        }
        "std::iter::fold" => {
            let mut acc = args[1].clone();
            for v in want_vec(&args[0])?.iter() {
                acc = interp.apply(&args[2], vec![acc, v.clone()])?;
            }
            Ok(acc)
        }
        "std::option::map" | "std::option::and_then" | "std::option::filter" => {
            let which = path.rsplit("::").next().unwrap_or("");
            let Some(inner) = option_value(&args[0]) else {
                return Ok(args[0].clone());
            };
            let out = interp.apply(&args[1], vec![inner.clone()])?;
            Ok(match which {
                "map" => Value::some(out),
                "and_then" => out,
                _ => match out {
                    Value::Bool(true) => args[0].clone(),
                    Value::Bool(false) => Value::none(),
                    other => {
                        return err(format!("filter predicate returned {}", other.type_name()));
                    }
                },
            })
        }
        "std::option::ok_or" => Ok(match option_value(&args[0]) {
            Some(v) => Value::Ok(Box::new(v.clone())),
            None => Value::Err(Box::new(args[1].clone())),
        }),
        "std::option::unwrap_or_else" => match option_value(&args[0]) {
            Some(v) => Ok(v.clone()),
            None => interp.apply(&args[1], vec![]),
        },
        "std::option::expect" => match option_value(&args[0]) {
            Some(v) => Ok(v.clone()),
            None => err(want_str(&args[1])?.to_string()),
        },
        "std::result::is_ok" => Ok(Value::Bool(matches!(args[0], Value::Ok(_)))),
        "std::result::is_err" => Ok(Value::Bool(matches!(args[0], Value::Err(_)))),
        "std::result::unwrap" => match &args[0] {
            Value::Ok(v) => Ok((**v).clone()),
            Value::Err(e) => err(format!("called `unwrap` on `Err`: {e}")),
            other => err(format!("expected a Result, found {}", other.type_name())),
        },
        "std::result::expect" => match &args[0] {
            Value::Ok(v) => Ok((**v).clone()),
            Value::Err(e) => err(format!("{}: {e}", want_str(&args[1])?)),
            other => err(format!("expected a Result, found {}", other.type_name())),
        },
        "std::result::unwrap_or" => match &args[0] {
            Value::Ok(v) => Ok((**v).clone()),
            _ => Ok(args[1].clone()),
        },
        "std::result::unwrap_or_else" => match &args[0] {
            Value::Ok(v) => Ok((**v).clone()),
            Value::Err(e) => interp.apply(&args[1], vec![(**e).clone()]),
            other => err(format!("expected a Result, found {}", other.type_name())),
        },
        "std::result::map" => match &args[0] {
            Value::Ok(v) => Ok(Value::Ok(Box::new(
                interp.apply(&args[1], vec![(**v).clone()])?,
            ))),
            other => Ok(other.clone()),
        },
        "std::result::map_err" => match &args[0] {
            Value::Err(e) => Ok(Value::Err(Box::new(
                interp.apply(&args[1], vec![(**e).clone()])?,
            ))),
            other => Ok(other.clone()),
        },
        "std::result::and_then" => match &args[0] {
            Value::Ok(v) => interp.apply(&args[1], vec![(**v).clone()]),
            other => Ok(other.clone()),
        },
        "std::result::ok" => Ok(match &args[0] {
            Value::Ok(v) => Value::some((**v).clone()),
            _ => Value::none(),
        }),
        "std::result::err" => Ok(match &args[0] {
            Value::Err(e) => Value::some((**e).clone()),
            _ => Value::none(),
        }),
        "std::iter::enumerate" => Ok(Value::vec(
            want_vec(&args[0])?
                .into_iter()
                .enumerate()
                .map(|(i, v)| Value::Tuple(Arc::new(vec![Value::Int(i as i64), v])))
                .collect(),
        )),
        "std::iter::zip" => Ok(Value::vec(
            want_vec(&args[0])?
                .into_iter()
                .zip(want_vec(&args[1])?)
                .map(|(a, b)| Value::Tuple(Arc::new(vec![a, b])))
                .collect(),
        )),
        "std::iter::sum" => {
            if let Some(res) = crate::vec_kernel::try_sum(&args[0]) {
                return res;
            }
            let items = want_vec(&args[0])?;
            if items.iter().any(|v| matches!(v, Value::Float(_))) {
                let mut xs = Vec::with_capacity(items.len());
                for v in items.iter() {
                    match v {
                        Value::Float(x) => xs.push(*x),
                        Value::Int(i) => xs.push(*i as f64),
                        other => return err(format!("cannot sum {}", other.type_name())),
                    }
                }
                Ok(Value::Float(crate::accum::pairwise_sum(&xs)))
            } else {
                let mut total: i64 = 0;
                for v in items.iter() {
                    match v {
                        Value::Int(i) => {
                            total = total
                                .checked_add(*i)
                                .ok_or_else(|| RuntimeError::new("integer overflow in `sum`"))?;
                        }
                        other => return err(format!("cannot sum {}", other.type_name())),
                    }
                }
                Ok(Value::Int(total))
            }
        }
        "std::iter::min" | "std::iter::max" => {
            let items = want_vec(&args[0])?;
            let want_max = path.ends_with("max");
            let mut best: Option<Value> = None;
            for v in items {
                best = Some(match best {
                    None => v,
                    Some(b) => {
                        let less = crate::value::compare(&v, &b).map_err(RuntimeError::new)?
                            == std::cmp::Ordering::Less;
                        if less != want_max { v } else { b }
                    }
                });
            }
            Ok(Value::option(best))
        }
        "std::iter::skip" => {
            let n = match &args[1] {
                Value::Int(n) => usize::try_from(*n).unwrap_or(0),
                other => {
                    return err(format!(
                        "`skip` needs an integer, found {}",
                        other.type_name()
                    ));
                }
            };
            Ok(Value::vec(
                want_vec(&args[0])?.into_iter().skip(n).collect(),
            ))
        }
        "std::iter::count" => {
            let items = want_vec(&args[0])?;
            let Some(f) = args.get(1) else {
                return Ok(Value::Int(items.len() as i64));
            };
            let mut n = 0;
            for v in items.iter() {
                match interp.apply(f, vec![v.clone()])? {
                    Value::Bool(true) => n += 1,
                    Value::Bool(false) => {}
                    other => return err(format!("count predicate returned {}", other.type_name())),
                }
            }
            Ok(Value::Int(n))
        }
        "std::iter::insert" => {
            let Value::Vec(v) = &args[0] else {
                return err("`insert` needs a List");
            };
            let i = list_index(&args[1])?;
            if !v.insert_at(i, args[2].clone()) {
                return err("`insert`: the index is past the end of the list");
            }
            Ok(Value::Unit)
        }
        "std::iter::remove" => {
            let Value::Vec(v) = &args[0] else {
                return err("`remove` needs a List");
            };
            Ok(Value::option(v.remove_at(list_index(&args[1])?)))
        }
        "std::iter::append" | "std::iter::push_all" => {
            let Value::Vec(v) = &args[0] else {
                return err("`append` needs a List");
            };
            for item in want_vec(&args[1])? {
                v.push(item);
            }
            Ok(Value::Unit)
        }
        "std::iter::compact" => {
            let mut out: Vec<Value> = Vec::new();
            for item in want_vec(&args[0])? {
                if let Value::Enum(e) = &item
                    && e.name == "Option"
                    && e.variant == "Some"
                {
                    if let Some(v) = e.fields.first() {
                        out.push(v.clone());
                    }
                }
            }
            Ok(Value::vec(out))
        }
        "std::iter::unique" => {
            let mut out: Vec<Value> = Vec::new();
            for item in want_vec(&args[0])? {
                if !out.iter().any(|v| v.equals(&item)) {
                    out.push(item);
                }
            }
            Ok(Value::vec(out))
        }
        "std::iter::flat_map" => {
            let f = args[1].clone();
            if let Some(res) = crate::vec_kernel::try_flat_map(interp, &mut args[0], &f) {
                return res;
            }
            let mut out: Vec<Value> = Vec::new();
            for item in want_vec(&args[0])? {
                out.extend(want_vec(&interp.apply(&args[1], vec![item])?)?);
            }
            Ok(Value::vec(out))
        }
        "std::iter::group_by" => {
            let groups = Value::map(Vec::new());
            let Value::Map(m) = &groups else {
                unreachable!()
            };
            for item in want_vec(&args[0])? {
                let key = interp.apply(&args[1], vec![item.clone()])?;
                let key = MapKey::from_value(&key).map_err(RuntimeError::new)?;
                match m.get(&key) {
                    Some(Value::Vec(group)) => group.push(item),
                    _ => m.insert(key, Value::vec(vec![item])),
                }
            }
            Ok(groups)
        }
        "std::iter::sort_by" => {
            let Value::Vec(v) = &args[0] else {
                return err("`sort_by` needs a List");
            };
            if let Some(plan) = crate::sort_native::comparator_plan(&args[1]) {
                // Native comparator fast path: extract each key once, then use Rust's stable sort.
                let mut keyed = Vec::with_capacity(v.len());
                for (i, item) in want_vec(&args[0])?.into_iter().enumerate() {
                    keyed.push((crate::sort_native::eval_key(&plan.key, &item)?, item, i));
                }
                let mut failure = None;
                keyed.sort_by(|a, b| {
                    value_cmp(&a.0, &b.0)
                        .map(|o| if plan.ascending { o } else { o.reverse() })
                        .unwrap_or_else(|e| {
                            failure.get_or_insert(e);
                            std::cmp::Ordering::Equal
                        })
                        .then_with(|| a.2.cmp(&b.2))
                });
                if let Some(e) = failure {
                    return Err(e);
                }
                v.set_all(keyed.into_iter().map(|(_, item, _)| item).collect());
                return Ok(Value::Unit);
            }
            let mut items = v.snapshot();
            // Insertion sort: a stable sort that can carry an error out of the closure.
            for i in 1..items.len() {
                let mut j = i;
                while j > 0 {
                    // Ask whether `items[j]` comes before `items[j - 1]` so equal keys keep
                    // their original order with a strict `<` comparator, as the docs promise.
                    let before = match interp
                        .apply(&args[1], vec![items[j].clone(), items[j - 1].clone()])?
                    {
                        Value::Bool(b) => b,
                        other => {
                            return err(format!(
                                "`sort_by` needs a predicate giving a Bool, found {}",
                                other.type_name()
                            ));
                        }
                    };
                    if !before {
                        break;
                    }
                    items.swap(j - 1, j);
                    j -= 1;
                }
            }
            v.set_all(items);
            Ok(Value::Unit)
        }
        "std::iter::sort_by_key" => {
            let Value::Vec(v) = &args[0] else {
                return err("`sort_by_key` needs a List");
            };
            let plan = crate::sort_native::key_plan(&args[1]);
            let mut keyed = Vec::with_capacity(v.len());
            for (i, item) in want_vec(&args[0])?.into_iter().enumerate() {
                let key = match &plan {
                    Some(p) => crate::sort_native::eval_key(&p.expr, &item)?,
                    None => interp.apply(&args[1], vec![item.clone()])?,
                };
                keyed.push((key, item, i));
            }
            let mut failure = None;
            keyed.sort_by(|a, b| {
                value_cmp(&a.0, &b.0)
                    .unwrap_or_else(|e| {
                        failure.get_or_insert(e);
                        std::cmp::Ordering::Equal
                    })
                    .then_with(|| a.2.cmp(&b.2))
            });
            if let Some(e) = failure {
                return Err(e);
            }
            v.set_all(keyed.into_iter().map(|(_, item, _)| item).collect());
            Ok(Value::Unit)
        }
        "std::iter::index_of" => {
            let needle = &args[1];
            Ok(Value::option(
                want_vec(&args[0])?
                    .iter()
                    .position(|v| v.equals(needle))
                    .map(|i| Value::Int(i as i64)),
            ))
        }
        "std::iter::chunks" | "std::iter::windows" => {
            let windows = path.ends_with("windows");
            let n = want_usize(&args[1])?;
            if n == 0 {
                return err("`chunks` and `windows` need a size that is not zero");
            }
            let items = want_vec(&args[0])?;
            let groups: Vec<Value> = if windows {
                items.windows(n).map(|w| Value::vec(w.to_vec())).collect()
            } else {
                items.chunks(n).map(|c| Value::vec(c.to_vec())).collect()
            };
            Ok(Value::vec(groups))
        }
        "std::iter::min_by" | "std::iter::max_by" => {
            let want_max = path.ends_with("max_by");
            let mut best: Option<(Value, Value)> = None;
            for item in want_vec(&args[0])? {
                let key = interp.apply(&args[1], vec![item.clone()])?;
                let better = match &best {
                    None => true,
                    Some((_, current)) => {
                        let ord = value_cmp(&key, current)?;
                        if want_max {
                            ord == std::cmp::Ordering::Greater
                        } else {
                            ord == std::cmp::Ordering::Less
                        }
                    }
                };
                if better {
                    best = Some((item, key));
                }
            }
            Ok(Value::option(best.map(|(item, _)| item)))
        }
        "std::map::get_or" => {
            let Value::Map(m) = &args[0] else {
                return err("`get_or` needs a Map");
            };
            let key = MapKey::from_value(&args[1]).map_err(RuntimeError::new)?;
            Ok(m.get(&key).unwrap_or_else(|| args[2].clone()))
        }
        "std::map::update" => {
            let Value::Map(m) = &args[0] else {
                return err("`update` needs a Map");
            };
            let key = MapKey::from_value(&args[1]).map_err(RuntimeError::new)?;
            let current = m.get(&key);
            let next = interp.apply(&args[2], vec![Value::option(current)])?;
            match option_value(&next) {
                Some(v) => m.insert(key, v.clone()),
                None => {
                    m.remove(&key);
                }
            }
            Ok(Value::Unit)
        }
        "std::collect" => Ok(args[0].clone()),
        // Python's `print`: any number of values, separated by spaces.
        "std::io::print" | "std::io::println" => {
            let line = args
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            let line = if path == "std::io::println" {
                format!("{line}\n")
            } else {
                line
            };
            interp.write_out(&line).map(|()| Value::Unit)
        }
        "std::io::read_stdin" => {
            let mut text = String::new();
            Ok(
                match std::io::Read::read_to_string(&mut std::io::stdin(), &mut text) {
                    Ok(_) => Value::Ok(Box::new(Value::str(text))),
                    Err(e) => Value::Err(Box::new(Value::str(format!(
                        "cannot read the standard input: {e}"
                    )))),
                },
            )
        }
        "std::io::read_line" => {
            use std::io::BufRead;
            let mut line = String::new();
            let read = std::io::BufReader::new(std::io::stdin().lock()).read_line(&mut line);
            if let Ok(0) = read {
                return Ok(Value::str(""));
            }
            read.map_err(|e| RuntimeError::new(format!("cannot read a line: {e}")))?;
            if line.ends_with('\n') {
                line.pop();
                if line.ends_with('\r') {
                    line.pop();
                }
            }
            Ok(Value::str(line))
        }
        "std::io::eprint" | "std::io::eprintln" => {
            use std::io::Write;
            let text = want_str(&args[0])?;
            let mut err = std::io::stderr().lock();
            let written = if path.ends_with("eprintln") {
                writeln!(err, "{text}")
            } else {
                write!(err, "{text}")
            };
            written.and_then(|()| err.flush()).map_err(|e| {
                RuntimeError::new(format!("cannot write to the standard error: {e}"))
            })?;
            Ok(Value::Unit)
        }
        "std::io::is_terminal" => {
            use std::io::IsTerminal;
            Ok(Value::Bool(std::io::stdout().is_terminal()))
        }
        "std::http::Response::new" => Ok(Value::Native(Native::Response(Arc::new(
            crate::value::ResponseVal {
                status: 200,
                headers: Vec::new(),
                body: args[0].clone(),
                raw: None,
                events: None,
                forward: None,
            },
        )))),
        "std::http::Response::events" => Ok(Value::Native(Native::Response(Arc::new(
            crate::value::ResponseVal {
                status: 200,
                headers: Vec::new(),
                body: Value::Unit,
                raw: None,
                events: Some(args[0].clone()),
                forward: None,
            },
        )))),
        "std::http::Response::text" | "std::http::Response::html" => {
            let kind = if path.ends_with("::html") {
                "text/html"
            } else {
                "text/plain"
            };
            Ok(Value::Native(Native::Response(Arc::new(
                crate::value::ResponseVal {
                    status: 200,
                    headers: vec![("content-type".into(), format!("{kind}; charset=utf-8"))],
                    body: Value::Unit,
                    raw: Some(want_str(&args[0])?.as_bytes().to_vec()),
                    events: None,
                    forward: None,
                },
            ))))
        }
        "std::http::Response::bytes" => {
            let content_type = want_str(&args[1])?;
            if content_type.trim().is_empty() || content_type.contains(['\r', '\n']) {
                return err("Response.bytes: the content type is empty or has a line break");
            }
            Ok(Value::Native(Native::Response(Arc::new(
                crate::value::ResponseVal {
                    status: 200,
                    headers: vec![("content-type".into(), content_type.to_string())],
                    body: Value::Unit,
                    raw: Some(want_bytes(&args[0])?.to_vec()),
                    events: None,
                    forward: None,
                },
            ))))
        }
        "std::http::Status::BadRequest" => status(400, &args),
        "std::http::Status::Unauthorized" => status(401, &args),
        "std::http::Status::Forbidden" => status(403, &args),
        "std::http::Status::NotFound" => status(404, &args),
        "std::http::Status::Unprocessable" => status(422, &args),
        "std::http::Status::Internal" => status(500, &args),
        "std::ai::embeddings::OllamaEmbedder::new" => Ok(Value::Native(Native::Embedder(
            Arc::new(crate::value::EmbedderVal {
                model: want_str(&args[0])?,
                endpoint: if interp.is_live() {
                    Some(env_or("OLLAMA_HOST", "http://localhost:11434").into())
                } else {
                    None
                },
            }),
        ))),
        "std::ai::llm::OpenAIClient::new" => {
            // The key can also come later, from `with_key` (a key the visitor gives); a call without one says so.
            let endpoint = interp.is_live().then(|| {
                Arc::new((
                    env_or("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                    std::env::var("OPENAI_API_KEY").unwrap_or_default(),
                ))
            });
            Ok(Value::Native(Native::Llm(Arc::new(crate::value::LlmVal {
                model: want_str(&args[0])?,
                endpoint,
                options: Default::default(),
            }))))
        }
        "std::db::postgres::PostgresClient::connect" => Ok(Value::Native(Native::Postgres(
            Arc::new(crate::value::PgClient::new(&want_str(&args[0])?)),
        ))),
        "std::db::pgvector::PgVectorClient::connect" => Ok(Value::Native(Native::Db(
            interp.db_for(&want_str(&args[0])?)?,
        ))),
        other => err(format!(
            "std function `{other}` is not implemented by the runtime"
        )),
    }
}

/// `execute` and `query` of a `PostgresClient`. `result` is the type of the call, which says what a row is.
pub(crate) fn postgres_method(
    interp: &Interp,
    pg: &crate::value::PgClient,
    name: &str,
    args: &[Value],
    result: &Ty,
) -> Res {
    if !matches!(name, "execute" | "query") {
        return err(format!("PostgresClient has no method `{name}`"));
    }
    interp.require(&format!("std::db::postgres::PostgresClient::{name}"))?;
    if !interp.is_live() {
        return err(
            "`std.db.postgres` needs `--live`: there is no offline stand-in for SQL, so run the program with `telvax serve --live`",
        );
    }
    let sql = want_str(
        args.first()
            .ok_or_else(|| RuntimeError::new("missing the SQL"))?,
    )?;
    let params = postgres_params(args.get(1))?;
    #[cfg(feature = "live")]
    {
        let fail = |e: String| Value::Err(Box::new(Value::str(e)));
        if name == "execute" {
            return Ok(match pg.execute(&sql, &params) {
                Ok(n) => Value::Ok(Box::new(Value::Int(n))),
                Err(e) => fail(e),
            });
        }
        let Ty::Result(rows, _) = result else {
            return err(
                "`query` needs the type of its rows: `let rows: List[Job] = db.query(sql, params)?`",
            );
        };
        Ok(match pg.query(&sql, &params) {
            Ok(rows_json) => {
                match interp.value_from_json(rows, &serde_json::Value::Array(rows_json)) {
                    Ok(v) => Value::Ok(Box::new(v)),
                    Err(e) => fail(e),
                }
            }
            Err(e) => fail(e),
        })
    }
    #[cfg(not(feature = "live"))]
    {
        let _ = (pg, params, sql, result);
        err("this build of Telvax has no PostgreSQL support; build it with the `live` feature")
    }
}

/// The values of a list or a tuple, as the parameters of a statement.
fn postgres_params(v: Option<&Value>) -> Result<Vec<crate::value::PgParam>, RuntimeError> {
    use crate::value::PgParam;
    fn one(v: &Value) -> Result<PgParam, RuntimeError> {
        Ok(match v {
            Value::Str(s) => PgParam::Text(s.to_string()),
            Value::Int(i) => PgParam::Int(*i),
            Value::Float(x) => PgParam::Float(*x),
            Value::Bool(b) => PgParam::Bool(*b),
            Value::Enum(e) if e.name == "Option" && e.variant == "None" => PgParam::Null,
            Value::Enum(e) if e.name == "Option" => match e.fields.first() {
                Some(inner) => one(inner)?,
                None => PgParam::Null,
            },
            other => {
                return err(format!(
                    "a statement parameter must be a Text, Int, Float, Bool or an optional of those, found {}",
                    other.type_name()
                ));
            }
        })
    }
    match v {
        None => Ok(Vec::new()),
        Some(Value::Vec(items)) => items.snapshot().iter().map(one).collect(),
        Some(Value::Tuple(items)) => items.iter().map(one).collect(),
        Some(other) => err(format!(
            "the parameters must be a list or a tuple, found {}",
            other.type_name()
        )),
    }
}

pub(crate) fn want_i64(v: &Value) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i),
        other => err(format!("expected an Int, found {}", other.type_name())),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn random_fill(buf: &mut [u8]) -> Result<(), RuntimeError> {
    getrandom::fill(buf).or_else(|e| err(format!("the operating system gave no random bytes: {e}")))
}

#[cfg(target_arch = "wasm32")]
fn random_fill(_: &mut [u8]) -> Result<(), RuntimeError> {
    err("std.random is not available in the browser")
}

/// A `List[Int]`.
pub(crate) fn want_ints(v: &Value) -> Result<Vec<i64>, RuntimeError> {
    want_vec(v)?.iter().map(want_i64).collect()
}

/// A `List[Float]` (whole numbers too).
pub(crate) fn want_floats(v: &Value) -> Result<Vec<f64>, RuntimeError> {
    want_vec(v)?.iter().map(want_f64).collect()
}

pub(crate) fn want_f64(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i as f64),
        Value::Float(x) => Ok(*x),
        other => err(format!("expected a number, found {}", other.type_name())),
    }
}

/// The part of a sequence of `len` items that `xs[from:to]` selects. A negative bound counts from
/// the end, and a bound past either end stops at it.
pub(crate) fn slice_bounds(
    len: usize,
    from: &Value,
    to: &Value,
) -> Result<(usize, usize), RuntimeError> {
    let at = |i: i64| -> usize {
        if i < 0 {
            (len as i64).saturating_add(i).max(0) as usize
        } else {
            (i as usize).min(len)
        }
    };
    let (from, to) = (at(want_i64(from)?), at(want_i64(to)?));
    Ok((from.min(to), to))
}

fn math_pow(base: &Value, exp: &Value) -> Res {
    match (base, exp) {
        (Value::Int(b), Value::Int(e)) => {
            let e = u32::try_from(*e).map_err(|_| {
                RuntimeError::new("a negative exponent needs a Float: write `2.0 ** -1`")
            })?;
            b.checked_pow(e)
                .map(Value::Int)
                .ok_or_else(|| RuntimeError::new("integer overflow"))
        }
        (b, e) => Ok(Value::Float(want_f64(b)?.powf(want_f64(e)?))),
    }
}

fn math_floor_div(a: &Value, b: &Value) -> Res {
    match (a, b) {
        (Value::Int(_), Value::Int(0)) => err("division by zero"),
        (Value::Int(a), Value::Int(b)) => {
            let q = a
                .checked_div(*b)
                .ok_or_else(|| RuntimeError::new("integer overflow"))?;
            Ok(Value::Int(if a % b != 0 && ((*a < 0) != (*b < 0)) {
                q - 1
            } else {
                q
            }))
        }
        (a, b) => {
            let (a, b) = (want_f64(a)?, want_f64(b)?);
            if b == 0.0 {
                return err("division by zero");
            }
            Ok(Value::Float((a / b).floor()))
        }
    }
}

/// Euclid's algorithm on the magnitudes; the result fits in an `i64` except for `gcd(i64::MIN, 0)`.
fn gcd_unsigned(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn as_int(value: u64) -> Res {
    i64::try_from(value)
        .map(Value::Int)
        .map_err(|_| RuntimeError::new("integer overflow"))
}

fn math_gcd(a: &Value, b: &Value) -> Res {
    as_int(gcd_unsigned(
        want_i64(a)?.unsigned_abs(),
        want_i64(b)?.unsigned_abs(),
    ))
}

fn math_lcm(a: &Value, b: &Value) -> Res {
    let (a, b) = (want_i64(a)?.unsigned_abs(), want_i64(b)?.unsigned_abs());
    let g = gcd_unsigned(a, b);
    if g == 0 {
        return Ok(Value::Int(0));
    }
    as_int(
        (a / g)
            .checked_mul(b)
            .ok_or_else(|| RuntimeError::new("integer overflow"))?,
    )
}

fn math_factorial(v: &Value) -> Res {
    let n = want_i64(v)?;
    if n < 0 {
        return err("factorial needs a whole number that is not negative");
    }
    let mut result: i64 = 1;
    for i in 2..=n {
        result = result
            .checked_mul(i)
            .ok_or_else(|| RuntimeError::new("integer overflow"))?;
    }
    Ok(Value::Int(result))
}

fn math_binom(n: &Value, k: &Value) -> Res {
    let (n, k) = (want_i64(n)?, want_i64(k)?);
    if n < 0 || k < 0 {
        return err("binom needs whole numbers that are not negative");
    }
    if k > n {
        return Ok(Value::Int(0));
    }
    let k = k.min(n - k);
    let mut result: i64 = 1;
    for i in 1..=k {
        result = result
            .checked_mul(n - k + i)
            .and_then(|r| r.checked_div(i))
            .ok_or_else(|| RuntimeError::new("integer overflow"))?;
    }
    Ok(Value::Int(result))
}

fn math_clamp_value(x: &Value, lo: &Value, hi: &Value) -> Res {
    let (lo_f, hi_f) = (want_f64(lo)?, want_f64(hi)?);
    if lo_f > hi_f {
        return err("clamp: the lower bound is above the upper bound");
    }
    if let (Value::Int(_), Value::Int(_), Value::Int(_)) = (x, lo, hi) {
        Ok(Value::Int(want_i64(x)?.clamp(want_i64(lo)?, want_i64(hi)?)))
    } else {
        let x = want_f64(x)?;
        // Comparisons, unlike `f64::clamp`, keep a NaN argument as NaN.
        Ok(Value::Float(if x < lo_f {
            lo_f
        } else if x > hi_f {
            hi_f
        } else {
            x
        }))
    }
}

fn math_sign(v: &Value) -> Res {
    match v {
        Value::Int(i) => Ok(Value::Int(i.signum())),
        other => {
            let x = want_f64(other)?;
            Ok(Value::Float(if x == 0.0 { x } else { x.signum() }))
        }
    }
}

/// The range of an integer type, in a wide enough signed integer to check every operation.
fn int_bounds(ty: &Ty) -> Option<(i128, i128)> {
    if let Ty::Option(inner) = ty {
        return int_bounds(inner);
    }
    Some(match ty {
        Ty::Prim(Prim::I8) => (i8::MIN as i128, i8::MAX as i128),
        Ty::Prim(Prim::I16) => (i16::MIN as i128, i16::MAX as i128),
        Ty::Prim(Prim::I32) => (i32::MIN as i128, i32::MAX as i128),
        Ty::Prim(Prim::I64) | Ty::IntVar(_) | Ty::Unknown => (i64::MIN as i128, i64::MAX as i128),
        Ty::Prim(Prim::U8) => (0, u8::MAX as i128),
        Ty::Prim(Prim::U16) => (0, u16::MAX as i128),
        Ty::Prim(Prim::U32) => (0, u32::MAX as i128),
        Ty::Prim(Prim::U64) => (0, u64::MAX as i128),
        _ => return None,
    })
}

#[derive(Clone, Copy)]
enum IntMode {
    Checked,
    Wrapping,
    Saturating,
}

/// The checked, wrapping and saturating arithmetic of #445 on `Int` and the sized integers.
fn int_math(path: &str, args: &[Value], result: &Ty, mode: IntMode) -> Res {
    let op = path.rsplit("::").next().unwrap_or(path);
    let op = op
        .strip_prefix("checked_")
        .or_else(|| op.strip_prefix("wrapping_"))
        .or_else(|| op.strip_prefix("saturating_"))
        .unwrap_or(op);
    let bounds = int_bounds(result).ok_or_else(|| {
        RuntimeError::new(format!(
            "`{path}` needs an integer result type, found `{result}`"
        ))
    })?;
    let a = want_i64(&args[0])? as i128;
    let b = want_i64(&args[1])? as i128;
    let exact = match op {
        "add" => Some(a + b),
        "sub" => Some(a - b),
        "mul" => Some(a * b),
        "div" | "rem" if b == 0 => None,
        "div" => Some(a / b),
        "rem" => Some(a % b),
        _ => return err(format!("unknown integer operation `{op}`")),
    };
    let value = match mode {
        IntMode::Checked => match exact {
            Some(v) if (bounds.0..=bounds.1).contains(&v) => v,
            _ => return Ok(Value::none()),
        },
        IntMode::Wrapping => {
            let width = bounds.1 - bounds.0 + 1;
            (exact.unwrap_or(0) - bounds.0).rem_euclid(width) + bounds.0
        }
        IntMode::Saturating => match exact {
            Some(v) => v.clamp(bounds.0, bounds.1),
            None => {
                if b == 0 {
                    return err("division by zero");
                }
                bounds.1
            }
        },
    };
    let value = i64::try_from(value)
        .map(Value::Int)
        .map_err(|_| RuntimeError::new("integer overflow"))?;
    Ok(match mode {
        IntMode::Checked => Value::some(value),
        _ => value,
    })
}

/// `{value:spec}` in an f-string: `[[fill]align][sign][#][0][width][grouping][.precision][type]`.
/// The alignments are `<`, `>`, `^` and `=` (padding between the sign and the digits), the signs
/// `+`, `-` and a space, the groupings `,` and `_`, and the types `s`, `d`, `f`, `F`, `e`, `E`,
/// `g`, `G`, `x`, `X`, `o`, `b`, `c` and `%`. `shown` is how the value reads without a type.
pub(crate) fn format_value(v: &Value, shown: &str, spec: &str) -> Result<String, RuntimeError> {
    let bad = || {
        RuntimeError::new(format!(
            "`{spec}` is not a format; write for example `.2f`, `>8`, `05d`, `+.1e` or `,`"
        ))
    };
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0;
    let (mut fill, mut align) = (' ', None);
    if chars.len() >= 2 && matches!(chars[1], '<' | '>' | '^' | '=') {
        (fill, align) = (chars[0], Some(chars[1]));
        i = 2;
    } else if chars
        .first()
        .is_some_and(|c| matches!(c, '<' | '>' | '^' | '='))
    {
        align = Some(chars[0]);
        i = 1;
    }
    let sign = match chars.get(i) {
        Some(&c @ ('+' | '-' | ' ')) => {
            i += 1;
            c
        }
        _ => '-',
    };
    let alternate = chars.get(i) == Some(&'#');
    if alternate {
        i += 1;
    }
    let zero = chars.get(i) == Some(&'0');
    if zero {
        i += 1;
    }
    let number = |i: &mut usize| -> Option<usize> {
        let start = *i;
        while chars.get(*i).is_some_and(char::is_ascii_digit) {
            *i += 1;
        }
        chars[start..*i].iter().collect::<String>().parse().ok()
    };
    let width = number(&mut i).unwrap_or(0);
    let group = match chars.get(i) {
        Some(&c @ (',' | '_')) => {
            i += 1;
            Some(c)
        }
        _ => None,
    };
    let precision = if chars.get(i) == Some(&'.') {
        i += 1;
        Some(number(&mut i).ok_or_else(bad)?)
    } else {
        None
    };
    let kind = chars.get(i).copied();
    if i + usize::from(kind.is_some()) != chars.len() {
        return Err(bad());
    }
    let needs_int = |what: &str| RuntimeError::new(format!("`{spec}` needs an Int, found {what}",));
    // The digits of the number (without its sign), and whether it is negative.
    let (mut digits, negative, numeric) = match (kind, v) {
        (Some('x' | 'X' | 'o' | 'b' | 'd' | 'c'), Value::Int(n)) => {
            let magnitude = n.unsigned_abs();
            let text = match kind {
                Some('x') => format!("{magnitude:x}"),
                Some('X') => format!("{magnitude:X}"),
                Some('o') => format!("{magnitude:o}"),
                Some('b') => format!("{magnitude:b}"),
                Some('c') => {
                    let c = u32::try_from(*n)
                        .ok()
                        .and_then(char::from_u32)
                        .ok_or_else(|| RuntimeError::new(format!("{n} is not a character")))?;
                    return Ok(pad(&c.to_string(), width, fill, align.unwrap_or('<')));
                }
                _ => magnitude.to_string(),
            };
            (text, *n < 0, true)
        }
        (Some('x' | 'X' | 'o' | 'b' | 'd' | 'c'), other) => {
            return Err(needs_int(other.type_name()));
        }
        (Some(t @ ('f' | 'F' | 'e' | 'E' | 'g' | 'G' | '%')), v) => {
            let x = want_f64(v)?;
            let x = if t == '%' { x * 100.0 } else { x };
            let text = if !x.is_finite() {
                if x.is_nan() { "nan" } else { "inf" }.to_string()
            } else {
                match t {
                    'f' | 'F' | '%' => format!("{:.*}", precision.unwrap_or(6), x.abs()),
                    'e' | 'E' => exponent_form(x.abs(), precision.unwrap_or(6)),
                    _ => general_form(x.abs(), precision.unwrap_or(6), false),
                }
            };
            let text = match t {
                'E'..='G' => text.to_uppercase(),
                '%' => format!("{text}%"),
                _ => text,
            };
            (text, x.is_sign_negative() && !x.is_nan(), true)
        }
        (None | Some('s'), Value::Float(x)) if precision.is_some() => {
            let mut text = general_form(x.abs(), precision.unwrap_or(6).max(1), true);
            if !x.is_finite() {
                text = if x.is_nan() { "nan" } else { "inf" }.to_string();
            }
            (text, x.is_sign_negative() && !x.is_nan(), true)
        }
        (None | Some('s'), Value::Str(s)) if precision.is_some() => {
            let text: String = s.chars().take(precision.unwrap_or(0)).collect();
            return Ok(pad(&text, width, fill, align.unwrap_or('<')));
        }
        (None | Some('s'), Value::Int(n)) => (n.unsigned_abs().to_string(), *n < 0, true),
        (None | Some('s'), Value::Float(x)) => {
            let text = shown.strip_prefix('-').unwrap_or(shown).to_string();
            (text, x.is_sign_negative() && !x.is_nan(), true)
        }
        (None | Some('s'), _) => {
            return Ok(pad(shown, width, fill, align.unwrap_or('<')));
        }
        _ => return Err(bad()),
    };
    if numeric && let Some(sep) = group {
        digits = group_digits(&digits, sep, matches!(kind, Some('x' | 'X' | 'o' | 'b')));
    }
    let prefix = match (alternate, kind) {
        (true, Some('x')) => "0x",
        (true, Some('X')) => "0X",
        (true, Some('o')) => "0o",
        (true, Some('b')) => "0b",
        _ => "",
    };
    let sign_text = if negative {
        "-"
    } else {
        match sign {
            '+' => "+",
            ' ' => " ",
            _ => "",
        }
    };
    let head = format!("{sign_text}{prefix}");
    let len = head.chars().count() + digits.chars().count();
    if len >= width {
        return Ok(format!("{head}{digits}"));
    }
    let gap = width - len;
    // `0` pads with zeros between the sign and the digits, unless an alignment was asked for.
    let (fill, align) = match (zero, align) {
        (true, None) => ('0', '='),
        (_, Some(a)) => (fill, a),
        (_, None) => (fill, '>'),
    };
    let make = |n: usize| fill.to_string().repeat(n);
    Ok(match align {
        '<' => format!("{head}{digits}{}", make(gap)),
        '^' => format!("{}{head}{digits}{}", make(gap / 2), make(gap - gap / 2)),
        '=' => format!("{head}{}{digits}", make(gap)),
        _ => format!("{}{head}{digits}", make(gap)),
    })
}

fn pad(text: &str, width: usize, fill: char, align: char) -> String {
    let len = text.chars().count();
    if len >= width {
        return text.to_string();
    }
    let gap = width - len;
    let make = |n: usize| fill.to_string().repeat(n);
    match align {
        '>' | '=' => format!("{}{text}", make(gap)),
        '^' => format!("{}{text}{}", make(gap / 2), make(gap - gap / 2)),
        _ => format!("{text}{}", make(gap)),
    }
}

/// `1234567.5` with `,` or `_` between the groups of three digits of its whole part (four for
/// hexadecimal, octal and binary).
fn group_digits(text: &str, sep: char, wide: bool) -> String {
    let size = if wide { 4 } else { 3 };
    if wide && sep == ',' {
        return text.to_string();
    }
    let split = text.find(['.', 'e', 'E', '%']).unwrap_or(text.len());
    let (whole, rest) = text.split_at(split);
    let mut out = String::new();
    for (n, c) in whole.chars().enumerate() {
        if n > 0 && (whole.len() - n) % size == 0 {
            out.push(sep);
        }
        out.push(c);
    }
    format!("{out}{rest}")
}

/// `1.5e+03`: the form of `{x:e}`, with the exponent signed and at least two digits.
fn exponent_form(x: f64, precision: usize) -> String {
    let text = format!("{x:.precision$e}");
    let (mantissa, exp) = text.split_once('e').unwrap_or((&text, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    format!(
        "{mantissa}e{}{:02}",
        if exp < 0 { '-' } else { '+' },
        exp.abs()
    )
}

/// The form of `{x:g}`: `precision` significant digits, in the exponent form when the number is
/// very large or very small, and without trailing zeros. With `point` a whole number keeps a
/// `.0` (what a float shows when no type was given).
fn general_form(x: f64, precision: usize, point: bool) -> String {
    let precision = precision.max(1);
    if x == 0.0 {
        return if point { "0.0" } else { "0" }.to_string();
    }
    let sci = format!("{:.*e}", precision - 1, x);
    let exp: i32 = sci
        .split_once('e')
        .and_then(|(_, e)| e.parse().ok())
        .unwrap_or(0);
    let strip = |text: String| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        }
    };
    if exp < -4 || exp >= precision as i32 {
        let (mantissa, _) = sci.split_once('e').unwrap_or((&sci, "0"));
        return format!(
            "{}e{}{:02}",
            strip(mantissa.to_string()),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        );
    }
    let decimals = (precision as i32 - 1 - exp).max(0) as usize;
    let text = strip(format!("{x:.decimals$}"));
    if point && !text.contains('.') {
        format!("{text}.0")
    } else {
        text
    }
}

fn arg(args: &[Value], i: usize) -> Result<&Value, RuntimeError> {
    args.get(i)
        .ok_or_else(|| RuntimeError::new(format!("missing argument {}", i + 1)))
}

fn want_set(v: &Value) -> Result<&Arc<crate::value::SetVal>, RuntimeError> {
    match v {
        Value::Set(s) => Ok(s),
        other => err(format!("expected a Set, found {}", other.type_name())),
    }
}

/// `receiver.name(args)`. For vector-store query builders the piped query is `args[0]`.
#[allow(clippy::needless_return)]
pub(crate) fn call_method(
    receiver: &Value,
    name: &str,
    args: crate::value::Args,
    interp: Option<&Interp>,
) -> Res {
    match receiver {
        Value::Str(s) => match name {
            "is_empty" => Ok(Value::Bool(s.is_empty())),
            "len" => Ok(Value::Int(s.len() as i64)),
            "trim" => Ok(Value::str(s.trim())),
            // An ASCII text is changed byte by byte, and one that has nothing to change is given back
            // as it is, with no copy.
            "to_lowercase" if s.is_ascii() => Ok(if s.bytes().any(|b| b.is_ascii_uppercase()) {
                Value::ascii_case(s, false)
            } else {
                receiver.clone()
            }),
            "to_uppercase" if s.is_ascii() => Ok(if s.bytes().any(|b| b.is_ascii_lowercase()) {
                Value::ascii_case(s, true)
            } else {
                receiver.clone()
            }),
            "to_lowercase" => Ok(Value::str(s.to_lowercase())),
            "to_uppercase" => Ok(Value::str(s.to_uppercase())),
            "contains" => Ok(Value::Bool(s.contains(&*want_str(arg(&args, 0)?)?))),
            "starts_with" => Ok(Value::Bool(s.starts_with(&*want_str(arg(&args, 0)?)?))),
            "ends_with" => Ok(Value::Bool(s.ends_with(&*want_str(arg(&args, 0)?)?))),
            "replace" => Ok(Value::str(
                s.replace(&*want_str(arg(&args, 0)?)?, &want_str(arg(&args, 1)?)?),
            )),
            "find" => {
                let needle = want_str(arg(&args, 0)?)?;
                Ok(Value::option(
                    s.find(&*needle).map(|i| Value::Int(i as i64)),
                ))
            }
            "to_int" => Ok(Value::option(s.trim().parse::<i64>().ok().map(Value::Int))),
            "to_float" => Ok(Value::option(
                s.trim().parse::<f64>().ok().map(Value::Float),
            )),
            "chars" => Ok(Value::vec(
                s.chars().map(|c| Value::str(c.to_string())).collect(),
            )),
            "lines" => Ok(Value::vec(s.lines().map(Value::str).collect())),
            "split" => {
                let sep = want_str(arg(&args, 0)?)?;
                if sep.is_empty() {
                    return err("`split` needs a separator that is not empty");
                }
                Ok(Value::vec(s.split(&*sep).map(Value::str).collect()))
            }
            "trim_start" => Ok(Value::str(s.trim_start())),
            "trim_end" => Ok(Value::str(s.trim_end())),
            "strip_prefix" => {
                let prefix = want_str(arg(&args, 0)?)?;
                Ok(Value::option(s.strip_prefix(&*prefix).map(Value::str)))
            }
            "strip_suffix" => {
                let suffix = want_str(arg(&args, 0)?)?;
                Ok(Value::option(s.strip_suffix(&*suffix).map(Value::str)))
            }
            "split_once" => {
                let sep = want_str(arg(&args, 0)?)?;
                if sep.is_empty() {
                    return err("`split_once` needs a separator that is not empty");
                }
                Ok(Value::option(s.split_once(&*sep).map(|(a, b)| {
                    Value::Tuple(vec![Value::str(a), Value::str(b)].into())
                })))
            }
            "rsplit" => {
                let sep = want_str(arg(&args, 0)?)?;
                if sep.is_empty() {
                    return err("`rsplit` needs a separator that is not empty");
                }
                Ok(Value::vec(s.rsplit(&*sep).map(Value::str).collect()))
            }
            "pad_left" | "pad_right" => {
                let n = want_i64(arg(&args, 0)?)?;
                if n < 0 {
                    return err(format!("`{name}` needs a width that is not negative"));
                }
                let fill = want_str(arg(&args, 1)?)?;
                let mut chars = fill.chars();
                let Some(ch) = chars.next() else {
                    return err(format!("`{name}` needs a fill of one character"));
                };
                if chars.next().is_some() {
                    return err(format!("`{name}` needs a fill of one character"));
                }
                let width = n as usize;
                let have = s.chars().count();
                if have >= width {
                    return Ok(receiver.clone());
                }
                let pad: String = std::iter::repeat_n(ch, width - have).collect();
                Ok(Value::str(if name == "pad_left" {
                    format!("{pad}{s}")
                } else {
                    format!("{s}{pad}")
                }))
            }
            "count" => {
                let part = want_str(arg(&args, 0)?)?;
                if part.is_empty() {
                    return err("`count` needs a part that is not empty");
                }
                Ok(Value::Int(s.match_indices(&*part).count() as i64))
            }
            "is_digit" | "is_alpha" | "is_upper" => {
                let mut chars = s.chars();
                let (Some(ch), None) = (chars.next(), chars.next()) else {
                    return Ok(Value::Bool(false));
                };
                Ok(Value::Bool(match name {
                    "is_digit" => ch.is_numeric(),
                    "is_alpha" => ch.is_alphabetic(),
                    _ => ch.is_uppercase(),
                }))
            }
            "to_title" => {
                let mut out = String::new();
                let mut after_word = true;
                for ch in s.to_lowercase().chars() {
                    if after_word && ch.is_alphabetic() {
                        out.extend(ch.to_uppercase());
                    } else {
                        out.push(ch);
                    }
                    after_word = !ch.is_alphanumeric();
                }
                Ok(Value::str(out))
            }
            _ => err(format!("Text has no method `{name}`")),
        },
        Value::Table(t) => match name {
            "len" => Ok(Value::Int(t.rows() as i64)),
            "is_empty" => Ok(Value::Bool(t.rows() == 0)),
            _ => err(format!("Table has no method `{name}`")),
        },
        Value::LazyTable(t) => match name {
            "len" => Ok(Value::Int(crate::table::lazy_len(
                interp.expect("a lazy table needs an interpreter to stream its rows"),
                t,
            )? as i64)),
            "is_empty" => Ok(Value::Bool(
                crate::table::lazy_len(
                    interp.expect("a lazy table needs an interpreter to stream its rows"),
                    t,
                )? == 0,
            )),
            _ => err(format!("Table has no method `{name}`")),
        },
        Value::Vec(v) => match name {
            "is_empty" => Ok(Value::Bool(v.is_empty())),
            "len" => Ok(Value::Int(v.len() as i64)),
            "push" => {
                v.push(arg(&args, 0)?.clone());
                Ok(Value::Unit)
            }
            "contains" => {
                let needle = arg(&args, 0)?;
                Ok(Value::Bool(v.contains(needle)))
            }
            "first" => Ok(Value::option(v.get(0))),
            "last" => Ok(Value::option(v.len().checked_sub(1).and_then(|i| v.get(i)))),
            "pop" => Ok(Value::option(v.pop())),
            "get" => match arg(&args, 0)? {
                Value::Int(i) => Ok(Value::option(
                    usize::try_from(*i).ok().and_then(|i| v.get(i)),
                )),
                other => err(format!(
                    "`get` needs an integer index, found {}",
                    other.type_name()
                )),
            },
            "sort" => v.sort().map(|()| Value::Unit).map_err(RuntimeError::new),
            "reverse" => {
                v.reverse();
                Ok(Value::Unit)
            }
            // The checker desugars `xs.slice(a, b)` to `std.iter.slice(xs, a, b)`, but a direct
            // method call can still reach here (dynamic values, hand-written HIR, other front
            // ends). Dispatching it keeps the runtime in step with the checker's List methods.
            "slice" => {
                let items = v.snapshot();
                let (from, to) = slice_bounds(items.len(), arg(&args, 0)?, arg(&args, 1)?)?;
                Ok(Value::vec(items[from..to].to_vec()))
            }
            _ => err(format!("List has no method `{name}`")),
        },
        Value::Enum(e) if e.name == "Option" => match name {
            "is_some" => Ok(Value::Bool(e.variant == "Some")),
            "is_none" => Ok(Value::Bool(e.variant == "None")),
            "unwrap" => e
                .fields
                .first()
                .cloned()
                .ok_or_else(|| RuntimeError::new("called `unwrap` on `None`")),
            "unwrap_or" => Ok(e.fields.first().cloned().unwrap_or(arg(&args, 0)?.clone())),
            _ => err(format!("Option has no method `{name}`")),
        },
        Value::Map(m) => map_method(m, name, &args),
        Value::Set(s) => set_method(s, name, &args),
        Value::Native(Native::Response(r)) => {
            let mut next = (**r).clone();
            match name {
                "status" => next.status = want_i64(&args[0])?,
                "set_cookie" => {
                    let line = cookie_line(
                        &want_str(&args[0])?,
                        &want_str(&args[1])?,
                        -1,
                        "/",
                        true,
                        false,
                        "Lax",
                    )?;
                    next.headers.push(("set-cookie".into(), line));
                }
                "set_cookie_with" => {
                    let line = cookie_line(
                        &want_str(&args[0])?,
                        &want_str(&args[1])?,
                        want_i64(&args[2])?,
                        &want_str(&args[3])?,
                        want_bool(&args[4])?,
                        want_bool(&args[5])?,
                        &want_str(&args[6])?,
                    )?;
                    next.headers.push(("set-cookie".into(), line));
                }
                "header" => {
                    let key = want_str(&args[0])?.to_ascii_lowercase();
                    next.headers.retain(|(k, _)| *k != key);
                    next.headers.push((key, want_str(&args[1])?.to_string()));
                }
                _ => return err(format!("Response has no method `{name}`")),
            }
            Ok(Value::Native(Native::Response(Arc::new(next))))
        }
        Value::Native(Native::Upload(u)) => match name {
            "name" => Ok(Value::str(u.name.as_str())),
            "filename" => Ok(u
                .filename
                .as_deref()
                .map_or_else(Value::none, |f| Value::some(Value::str(f)))),
            "content_type" => Ok(u
                .content_type
                .as_deref()
                .map_or_else(Value::none, |f| Value::some(Value::str(f)))),
            "bytes" => Ok(Value::Native(Native::Bytes(u.data.clone()))),
            "text" => Ok(match std::str::from_utf8(&u.data) {
                Ok(t) => Value::Ok(Box::new(Value::str(t))),
                Err(e) => Value::Err(Box::new(Value::str(format!(
                    "the file is not UTF-8 text: invalid byte at position {}",
                    e.valid_up_to()
                )))),
            }),
            "len" => Ok(Value::Int(u.data.len() as i64)),
            _ => err(format!("Upload has no method `{name}`")),
        },
        Value::Native(Native::HttpResponse(r)) => match name {
            "status" => Ok(Value::Int(i64::from(r.status))),
            "ok" => Ok(Value::Bool((200..300).contains(&r.status))),
            "header" => {
                let wanted = want_str(&args[0])?.to_ascii_lowercase();
                // A header that came twice is joined with a comma, as HTTP says it may be.
                let all: Vec<&str> = r
                    .headers
                    .iter()
                    .filter(|(k, _)| *k == wanted)
                    .map(|(_, v)| v.as_str())
                    .collect();
                Ok(if all.is_empty() {
                    Value::none()
                } else {
                    Value::some(Value::str(all.join(", ")))
                })
            }
            "headers" => {
                let mut joined: Vec<(String, String)> = Vec::new();
                for (k, v) in &r.headers {
                    match joined.iter_mut().find(|(name, _)| name == k) {
                        Some((_, existing)) => {
                            existing.push_str(", ");
                            existing.push_str(v);
                        }
                        None => joined.push((k.clone(), v.clone())),
                    }
                }
                Ok(Value::map(
                    joined
                        .into_iter()
                        .map(|(k, v)| (MapKey::Str(k.into()), Value::str(v)))
                        .collect(),
                ))
            }
            "text" => Ok(match std::str::from_utf8(&r.body) {
                Ok(t) => Value::Ok(Box::new(Value::str(t))),
                Err(e) => Value::Err(Box::new(Value::str(format!(
                    "the body is not UTF-8 text: invalid byte at position {}; use `bytes()`",
                    e.valid_up_to()
                )))),
            }),
            "bytes" => Ok(Value::Native(Native::Bytes(r.body.clone()))),
            _ => err(format!("HttpResponse has no method `{name}`")),
        },
        Value::Native(Native::Bytes(b)) => match name {
            "len" => Ok(Value::Int(b.len() as i64)),
            "is_empty" => Ok(Value::Bool(b.is_empty())),
            "get" => {
                let i = want_i64(&args[0])?;
                Ok(match usize::try_from(i).ok().and_then(|i| b.get(i)) {
                    Some(x) => Value::some(Value::Int(i64::from(*x))),
                    None => Value::none(),
                })
            }
            "slice" => {
                let (from, to) = slice_bounds(b.len(), &args[0], &args[1])?;
                Ok(bytes_value(b[from..to].to_vec()))
            }
            "concat" => {
                let mut all = b.to_vec();
                all.extend_from_slice(&want_bytes(&args[0])?);
                Ok(bytes_value(all))
            }
            "to_text" => Ok(match std::str::from_utf8(b) {
                Ok(t) => Value::Ok(Box::new(Value::str(t))),
                Err(e) => Value::Err(Box::new(Value::str(format!(
                    "the bytes are not UTF-8 text: invalid byte at position {}",
                    e.valid_up_to()
                )))),
            }),
            "to_list" => Ok(Value::vec(
                b.iter().map(|x| Value::Int(i64::from(*x))).collect(),
            )),
            _ => err(format!("Bytes has no method `{name}`")),
        },
        Value::Native(Native::Sparse(m)) => crate::sparse::method(m, name, &args),
        Value::Native(Native::OnnxValue(t)) => crate::onnx::value_method(t, name, &args),
        Value::Native(Native::OnnxModel(_)) if name == "save" => {
            // `model.save(value, path)` is exactly `std.model.save(value, path)` (RFC 0034).
            let path = want_str(&args[1])?;
            Ok(model_save_value(&args[0], &path))
        }
        Value::Native(Native::OnnxModel(m)) => crate::onnx::model_method(m, name, &args),
        Value::Native(Native::CausalLM(m)) => crate::transformer::model_method(m, name, &args),
        Value::Native(Native::KVCache(c)) => crate::transformer::cache_method(c, name, &args),
        Value::Native(Native::TransformerConfig(c)) => {
            crate::transformer::config_method(c, name, &args)
        }
        Value::Native(Native::QuantizedTensor(q)) => crate::quantization::method(q, name, &args),
        Value::Native(Native::LoraOptions(o)) => match name {
            "scale" => Ok(Value::Float(o.scale())),
            "r" => Ok(Value::Int(o.r as i64)),
            "alpha" => Ok(Value::Float(o.alpha)),
            "dropout" => Ok(Value::Float(o.dropout)),
            other => err(format!("Options has no method `{other}`")),
        },
        Value::Native(Native::LoRAModel(m)) => crate::lora::method(m, name, &args),
        Value::Native(Native::LoraTrainer(t)) => crate::lora::trainer_method(t, name, &args),
        Value::Native(Native::Dataset(d)) => crate::data::method(d, name, &args),
        Value::Native(Native::EncodedDataset(d)) => crate::data::encoded_method(d, name, &args),
        Value::Native(Native::Batch(b)) => crate::data::batch_method(b, name, &args),
        Value::Native(Native::CheckpointState(st)) => crate::checkpoint::method(st, name, &args),
        Value::Native(Native::LatencyReport(r)) => crate::eval::report_method(r, name, &args),
        Value::Native(Native::Tokenizer(t)) => crate::onnx::tokenizer_method(t, name, &args),
        Value::Native(Native::Encoding(e)) => crate::onnx::encoding_method(e, name, &args),
        Value::Native(Native::Duration(s)) => match name {
            "seconds" => Ok(Value::Float(*s)),
            "minutes" => Ok(Value::Float(*s / 60.0)),
            "hours" => Ok(Value::Float(*s / 3600.0)),
            "days" => Ok(Value::Float(*s / 86_400.0)),
            "add" => Ok(Value::Native(Native::Duration(
                *s + want_duration(&args[0])?,
            ))),
            "sub" => Ok(Value::Native(Native::Duration(
                *s - want_duration(&args[0])?,
            ))),
            "compare" => {
                let other = want_duration(&args[0])?;
                Ok(Value::Int(if *s < other {
                    -1
                } else if *s > other {
                    1
                } else {
                    0
                }))
            }
            _ => err(format!("Duration has no method `{name}`")),
        },
        Value::Native(Native::Json(j)) => json_method(j, name, &args),
        Value::Native(Native::Scaler(s)) => crate::ml::scaler_method(s, name, &args),
        Value::Native(Native::LabelEncoder(e)) => crate::ml::encoder_method(e, name, &args),
        Value::Native(Native::Features(f)) => crate::ml::features_method(
            interp.expect("a Features method needs an interpreter"),
            f,
            name,
            &args,
        ),
        Value::Native(Native::NnTape(_))
        | Value::Native(Native::NnOptimizer(_))
        | Value::Native(Native::NnGrad(_)) => crate::nn::method(receiver, name, &args),
        Value::Native(Native::AutoTape(_))
        | Value::Native(Native::AutoVar(_))
        | Value::Native(Native::AutoGrad(_)) => crate::autograd::method(
            interp.expect("autograd methods need an interpreter"),
            receiver,
            name,
            &args,
        ),
        #[cfg(feature = "cuda")]
        Value::Native(Native::CudaVar(_) | Native::CudaGrads(_)) => crate::autograd::method(
            interp.expect("autograd methods need an interpreter"),
            receiver,
            name,
            &args,
        ),
        Value::Native(Native::OptV2(_))
        | Value::Native(Native::ScheduleV2(_))
        | Value::Native(Native::AccumulatorV2(_))
        | Value::Native(Native::StepReportV2(_)) => crate::optim_v2::method(
            interp.expect("optim methods need an interpreter"),
            receiver,
            name,
            &args,
        ),
        Value::Native(Native::Opt(_))
        | Value::Native(Native::Schedule(_))
        | Value::Native(Native::Accumulator(_))
        | Value::Native(Native::StepReport(_)) => crate::optim::method(receiver, name, &args),
        Value::Native(Native::Gbdt(_)) => crate::gbdt::method(receiver, name, &args),
        Value::Native(Native::LogisticSGDModel(_)) => {
            return crate::sgd::method(receiver, name, &args);
        }
        Value::Native(Native::Generator(g)) => match name {
            "int" => {
                let (low, high) = (want_i64(&args[0])?, want_i64(&args[1])?);
                if low > high {
                    return err(format!("Generator.int: low ({low}) is above high ({high})"));
                }
                // The span is at most 2^64: 0 stands for the whole range.
                let span = (i128::from(high) - i128::from(low) + 1) as u128;
                let offset = g.below(u64::try_from(span).unwrap_or(0));
                Ok(Value::Int((i128::from(low) + i128::from(offset)) as i64))
            }
            "float" => Ok(Value::Float(g.float())),
            "choice" => {
                let items = want_vec(&args[0])?;
                if items.is_empty() {
                    return err("Generator.choice: the list is empty");
                }
                Ok(items[g.below(items.len() as u64) as usize].clone())
            }
            "shuffle" | "sample" => {
                let mut items = want_vec(&args[0])?;
                let take = if name == "sample" {
                    let n = want_i64(&args[1])?;
                    if n < 0 || n as u64 > items.len() as u64 {
                        return err(format!(
                            "Generator.sample: {n} items asked for a list of {}; it has to be from 0 to the length",
                            items.len()
                        ));
                    }
                    n as usize
                } else {
                    items.len()
                };
                // Fisher-Yates from the front: each of the first `take` places gets one of the items left.
                for i in 0..take {
                    let j = i + g.below((items.len() - i) as u64) as usize;
                    items.swap(i, j);
                }
                items.truncate(take);
                Ok(Value::vec(items))
            }
            _ => err(format!("Generator has no method `{name}`")),
        },
        Value::Native(Native::TaskHandle(h)) => match name {
            "is_done" => Ok(Value::Bool(h.is_done())),
            "cancel" => {
                let was_running = !h.is_done();
                h.request_cancel();
                Ok(Value::Bool(was_running))
            }
            "wait" => {
                let secs = match args.first() {
                    None => f64::INFINITY,
                    Some(Value::Int(n)) => *n as f64,
                    Some(Value::Float(x)) => *x,
                    Some(other) => {
                        return err(format!(
                            "TaskHandle.wait: timeout must be a number, found {}",
                            other.type_name()
                        ));
                    }
                };
                let deadline = std::time::Instant::now()
                    + std::time::Duration::from_secs_f64(secs.clamp(0.0, 86_400.0));
                while !h.is_done() && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                if h.is_done() {
                    Ok(Value::Ok(Box::new(Value::Unit)))
                } else {
                    Ok(Value::Err(Box::new(Value::str(
                        "TaskHandle.wait timed out",
                    ))))
                }
            }
            _ => err(format!("TaskHandle has no method `{name}`")),
        },
        Value::Native(Native::RateLimiter(l)) => match name {
            "acquire" => {
                l.acquire();
                Ok(Value::Unit)
            }
            "available" => Ok(Value::Int(l.available() as i64)),
            _ => err(format!("`RateLimiter` has no method `{name}`")),
        },
        Value::Native(Native::Cache(cache)) => match name {
            "get" => Ok(Value::option(cache.get(&want_str(&args[0])?))),
            "set" => {
                cache.set(&want_str(&args[0])?, args[1].clone());
                Ok(Value::Unit)
            }
            "remove" => Ok(Value::option(cache.remove(&want_str(&args[0])?))),
            "clear" => Ok(Value::Int(cache.clear() as i64)),
            "len" => Ok(Value::Int(cache.len() as i64)),
            _ => err(format!("Cache has no method `{name}`")),
        },
        Value::Native(Native::Sink(sink)) => {
            let text = match name {
                "send" => sse_event(None, &event_text(&args[0])),
                "event" => sse_event(Some(&want_str(&args[0])?), &event_text(&args[1])),
                "comment" => sse_comment(&want_str(&args[0])?),
                _ => return err(format!("Sink has no method `{name}`")),
            };
            if (sink.0)(text) {
                Ok(Value::Unit)
            } else {
                err("the client closed the connection")
            }
        }
        Value::Native(Native::Request(r)) => match name {
            "cookie" => {
                let wanted = want_str(&args[0])?;
                Ok(request_cookie(&r.headers, &wanted)
                    .map_or_else(Value::none, |v| Value::some(Value::str(v))))
            }
            "header" => {
                let wanted = want_str(&args[0])?.to_ascii_lowercase();
                Ok(r.headers
                    .iter()
                    .find(|(k, _)| *k == wanted)
                    .map_or_else(Value::none, |(_, v)| Value::some(Value::str(v.as_str()))))
            }
            "method" => Ok(Value::str(r.method.as_str())),
            "path" => Ok(Value::str(r.path.as_str())),
            "body" => Ok(Value::Native(Native::Bytes(r.body.clone()))),
            "text" => Ok(match std::str::from_utf8(&r.body) {
                Ok(t) => Value::Ok(Box::new(Value::str(t))),
                Err(e) => Value::Err(Box::new(Value::str(format!(
                    "the body is not UTF-8 text: invalid byte at position {}",
                    e.valid_up_to()
                )))),
            }),
            // A field written twice keeps the last value, as most servers do.
            "form" => Ok(Value::map(
                r.form
                    .iter()
                    .map(|(k, v)| (MapKey::Str(k.as_str().into()), Value::str(v.as_str())))
                    .collect(),
            )),
            "uploads" => Ok(Value::vec(
                r.uploads
                    .iter()
                    .map(|u| Value::Native(Native::Upload(u.clone())))
                    .collect(),
            )),
            _ => err(format!("Request has no method `{name}`")),
        },
        Value::Native(Native::Embedder(client)) if name == "embed" => {
            let crate::value::EmbedderVal { model, endpoint } = &**client;
            let text = want_str(&args[0])?;
            match endpoint {
                #[cfg(feature = "live")]
                Some(host) => Ok(tensor(crate::services::ollama_embed(
                    host,
                    model,
                    &text,
                    EMBEDDING_DIM as usize,
                )?)),
                #[cfg(not(feature = "live"))]
                Some(_) => err("live mode is not available in this build"),
                None => {
                    let _ = model;
                    Ok(tensor(embed_text(&text)))
                }
            }
        }
        Value::Native(Native::LlmReply(r)) => match name {
            "text" => Ok(Value::str(r.text.as_str())),
            "stop_reason" => Ok(Value::str(r.stop_reason.as_str())),
            "input_tokens" => Ok(Value::Int(r.input_tokens)),
            "output_tokens" => Ok(Value::Int(r.output_tokens)),
            "tool_calls" => Ok(Value::vec(
                r.tool_calls
                    .iter()
                    .map(|c| Value::str(c.to_string()))
                    .collect(),
            )),
            _ => err(format!("LlmReply has no method `{name}`")),
        },
        Value::Native(Native::LlmError(e)) => match name {
            "kind" => Ok(Value::str(e.kind.as_str())),
            "message" => Ok(Value::str(e.message.as_str())),
            "retry_after" => Ok(e
                .retry_after
                .map_or_else(Value::none, |s| Value::some(Value::Float(s)))),
            _ => err(format!("LlmError has no method `{name}`")),
        },
        #[cfg(feature = "live")]
        Value::Native(Native::Sqlite(conn)) => {
            let guard = conn.lock().unwrap_or_else(|e| e.into_inner());
            let sql = want_str(&args[0])?;
            let params = &args[1..];
            match name {
                "execute" => crate::sqlite::execute(&guard, &sql, params),
                "query" => crate::sqlite::query(&guard, &sql, params),
                _ => err(format!("SqliteDb has no method `{name}`")),
            }
        }
        Value::Native(Native::Db(db)) => db_method(db, name, args.into_vec()),
        other => err(format!("{} has no method `{name}`", other.type_name())),
    }
}

fn map_method(m: &Arc<MapVal>, name: &str, args: &[Value]) -> Res {
    let key = |i: usize| MapKey::from_value(arg(args, i)?).map_err(RuntimeError::new);
    match name {
        "insert" => {
            m.insert(key(0)?, arg(args, 1)?.clone());
            Ok(Value::Unit)
        }
        "get" => Ok(Value::option(m.get(&key(0)?))),
        "remove" => Ok(Value::option(m.remove(&key(0)?))),
        "contains_key" => Ok(Value::Bool(m.contains(&key(0)?))),
        "len" => Ok(Value::Int(m.len() as i64)),
        "is_empty" => Ok(Value::Bool(m.is_empty())),
        "keys" => Ok(Value::vec(
            m.entries().iter().map(|(k, _)| k.to_value()).collect(),
        )),
        "values" => Ok(Value::vec(
            m.entries().into_iter().map(|(_, v)| v).collect(),
        )),
        "entries" => Ok(Value::vec(
            m.entries()
                .into_iter()
                .map(|(k, v)| Value::Tuple(Arc::new(vec![k.to_value(), v])))
                .collect(),
        )),
        _ => err(format!("Map has no method `{name}`")),
    }
}

fn set_method(s: &Arc<crate::value::SetVal>, name: &str, args: &[Value]) -> Res {
    match name {
        "insert" => {
            s.insert_value(arg(args, 0)?).map_err(RuntimeError::new)?;
            Ok(Value::Unit)
        }
        "insert_all" => {
            let Value::Vec(items) = arg(args, 0)? else {
                return err("insert_all needs a List of items");
            };
            items
                .with_slice(|slice| s.insert_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::Unit)
        }
        "remove" => {
            s.remove(&MapKey::from_value(arg(args, 0)?).map_err(RuntimeError::new)?);
            Ok(Value::Unit)
        }
        "contains" => Ok(Value::Bool(
            s.contains_value(arg(args, 0)?).map_err(RuntimeError::new)?,
        )),
        "contains_all" => {
            let Value::Vec(items) = arg(args, 0)? else {
                return err("contains_all needs a List of items");
            };
            let found = items
                .with_slice(|slice| s.contains_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::vec(found.into_iter().map(Value::Bool).collect()))
        }
        "count_present" => {
            let Value::Vec(items) = arg(args, 0)? else {
                return err("count_present needs a List of items");
            };
            let found = items
                .with_slice(|slice| s.count_values(slice))
                .map_err(RuntimeError::new)?;
            Ok(Value::Int(found as i64))
        }
        "len" => Ok(Value::Int(s.len() as i64)),
        "is_empty" => Ok(Value::Bool(s.is_empty())),
        "to_list" => Ok(Value::vec(s.items().iter().map(MapKey::to_value).collect())),
        _ => err(format!("Set has no method `{name}`")),
    }
}

fn db_method(db: &Arc<Db>, name: &str, args: Vec<Value>) -> Res {
    match name {
        "search_collection" => Ok(Value::Native(Native::Query(Arc::new(Query {
            db: db.clone(),
            collection: want_str(&args[0])?.to_string(),
            vector: None,
            limit: 10,
        })))),
        "with_vector" => {
            let mut q = want_query(&args[0])?;
            match &args[1] {
                Value::Tensor(t) => q.vector = Some(t.to_f32_vec()),
                other => return err(format!("expected a Tensor, found {}", other.type_name())),
            }
            Ok(Value::Native(Native::Query(Arc::new(q))))
        }
        "limit" => {
            let mut q = want_query(&args[0])?;
            q.limit = want_usize(&args[1])?;
            Ok(Value::Native(Native::Query(Arc::new(q))))
        }
        "execute" => execute(&want_query(&args[0])?),
        "insert" => {
            let Value::Tensor(t) = &args[3] else {
                return err("insert expects a Tensor vector");
            };
            db.insert(
                &want_str(&args[0])?,
                &want_str(&args[1])?,
                &want_str(&args[2])?,
                t.to_f32_vec(),
            )?;
            Ok(Value::Unit)
        }
        _ => err(format!("PgVectorClient has no method `{name}`")),
    }
}

fn want_query(v: &Value) -> Result<Query, RuntimeError> {
    match v {
        Value::Native(Native::Query(q)) => Ok((**q).clone()),
        other => err(format!(
            "expected a VectorQuery, found {}",
            other.type_name()
        )),
    }
}

fn execute(q: &Query) -> Res {
    let Some(vector) = &q.vector else {
        return err("vector query has no `with_vector(..)`");
    };
    #[cfg(feature = "live")]
    if let Some(pg) = &q.db.pg {
        let rows = pg.search(&q.collection, vector, q.limit)?;
        return Ok(Value::vec(
            rows.into_iter()
                .map(|(id, text, score)| row(&id, &text, score))
                .collect(),
        ));
    }
    let cols = q.db.collections.lock().unwrap_or_else(|e| e.into_inner());
    let mut scored: Vec<(f64, &crate::value::Doc)> = cols
        .get(&q.collection)
        .map(|docs| {
            docs.iter()
                .map(|d| {
                    let dot: f32 = d.vector.iter().zip(vector).map(|(a, b)| a * b).sum();
                    (f64::from(dot), d)
                })
                .collect()
        })
        .unwrap_or_default();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    let rows = scored
        .into_iter()
        .take(q.limit)
        .map(|(score, d)| row(&d.id, &d.text, score))
        .collect();
    Ok(Value::vec(rows))
}

/// A search hit: an object with `id`, `text` and `score`.
fn row(id: &str, text: &str, score: f64) -> Value {
    Value::Struct(Arc::new(StructVal {
        name: "Row".into(),
        fields: vec![
            ("id".into(), Value::str(id)),
            ("text".into(), Value::str(text)),
            ("score".into(), Value::Float(score)),
        ],
    }))
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/// `std::dist::map(items, f)`: `f(item)` for every item, in parallel, wherever the interpreter's
/// executor puts it. Results come back in input order.
fn dist_map(interp: &Interp, args: &[Value]) -> Res {
    let items = want_vec(&args[0])?;
    let Value::Func(name) = &args[1] else {
        return err("`std.dist.map` needs the name of a top-level function, not a closure");
    };
    if let Some(exec) = interp.executor() {
        let (_, ret) = interp
            .signature(name)
            .ok_or_else(|| RuntimeError::new(format!("no function `{name}`")))?;
        let payload: Vec<serde_json::Value> = items.iter().map(Value::to_json).collect();
        let (params, _) = interp.signature(name).expect("checked above");
        if params.len() != 1 {
            return err(format!(
                "`{name}` must take exactly one argument to be mapped"
            ));
        }
        let results = exec.map(name, payload).map_err(RuntimeError::new)?;
        if results.len() != items.len() {
            return err(format!(
                "the executor returned {} results for {} items",
                results.len(),
                items.len()
            ));
        }
        let ret = match ret {
            // A function returning `Result<T, E>` yields `T` per item; errors fail the whole map.
            Ty::Result(ok, _) => *ok,
            other => other,
        };
        let out = results
            .iter()
            .map(|j| {
                interp
                    .value_from_json(&ret, j)
                    .map_err(|e| RuntimeError::new(format!("result of `{name}`: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Value::vec(out));
    }

    // No executor: spread the calls over this machine's cores.
    let n = items.len();
    let workers = std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .min(n.max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<Value, RuntimeError>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let r = interp.apply(&args[1], vec![items[i].clone()]);
                    *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|s| {
            s.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(|| err("a worker thread stopped early"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Value::vec)
}

/// The value inside a `Some`, or `None` for `None`.
fn option_value(v: &Value) -> Option<&Value> {
    match v {
        Value::Enum(e) if e.name == "Option" => e.fields.first(),
        _ => None,
    }
}

/// `t` seconds since the epoch written in UTC with a strftime pattern.
fn time_format(t: f64, pattern: &str) -> Result<String, String> {
    use chrono::format::{Item, StrftimeItems};
    if !t.is_finite() {
        return Err(format!("std.time.format: {t} is not a time"));
    }
    let secs = t.floor();
    let nanos = ((t - secs) * 1e9).round().min(999_999_999.0) as u32;
    let moment = chrono::DateTime::from_timestamp(secs as i64, nanos)
        .ok_or_else(|| format!("std.time.format: {t} is outside the times that can be written"))?;
    let items: Vec<Item> = StrftimeItems::new(pattern).collect();
    if items.iter().any(|item| matches!(item, Item::Error)) {
        return Err(format!(
            "std.time.format: `{pattern}` is not a valid pattern (see `strftime`: `%Y`, `%m`, `%d`, `%H`, `%M`, `%S`)"
        ));
    }
    Ok(moment.format_with_items(items.iter()).to_string())
}

/// The seconds since the epoch of a time written with a strftime pattern: with an offset, a date and time,
/// or a date alone (midnight), the last two in UTC.
fn time_parse(text: &str, pattern: &str) -> Result<f64, String> {
    let seconds = |secs: i64, nanos: u32| secs as f64 + f64::from(nanos) / 1e9;
    if let Ok(t) = chrono::DateTime::parse_from_str(text, pattern) {
        return Ok(seconds(t.timestamp(), t.timestamp_subsec_nanos()));
    }
    if let Ok(t) = chrono::NaiveDateTime::parse_from_str(text, pattern) {
        let t = t.and_utc();
        return Ok(seconds(t.timestamp(), t.timestamp_subsec_nanos()));
    }
    if let Ok(d) = chrono::NaiveDate::parse_from_str(text, pattern) {
        return Ok(seconds(
            d.and_hms_opt(0, 0, 0)
                .map_or(0, |t| t.and_utc().timestamp()),
            0,
        ));
    }
    Err(format!("cannot read `{text}` as `{pattern}`"))
}

/// Seconds since 1970 of the times `std.time` takes: a number, an ISO `Date` or an ISO `Timestamp`.
/// The two ISO forms are the ones a `Table` column holds (see `crate::table::parse_date`).
fn time_seconds(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Str(s) if s.len() == 10 => Ok(f64::from(crate::table::parse_date(s)?) * 86_400.0),
        Value::Str(s) => Ok(crate::table::parse_timestamp(s)? as f64 / 1e6),
        Value::Native(Native::Duration(s)) => Ok(*s),
        other => want_f64(other),
    }
}

thread_local! {
    /// Parsing an IANA name walks the zone database; a program that converts thousands of times
    /// names the same zone each call, so remember it for the rest of the thread.
    static TIME_ZONES: RefCell<HashMap<String, chrono_tz::Tz>> = RefCell::new(HashMap::new());
}

fn time_zone(name: &str) -> Result<chrono_tz::Tz, RuntimeError> {
    if let Some(tz) = TIME_ZONES.with(|zones| zones.borrow().get(name).copied()) {
        return Ok(tz);
    }
    let tz = name.parse::<chrono_tz::Tz>().map_err(|_| {
        RuntimeError::new(format!(
            "`{name}` is not an IANA time zone (try `America/Sao_Paulo`)"
        ))
    })?;
    TIME_ZONES.with(|zones| {
        zones.borrow_mut().insert(name.to_string(), tz);
    });
    Ok(tz)
}

/// The wall-clock time in a zone at an instant.
fn time_local(t: f64, tz: chrono_tz::Tz) -> Result<chrono::NaiveDateTime, RuntimeError> {
    let secs = t.floor() as i64;
    let moment = chrono::DateTime::from_timestamp(secs, 0).ok_or_else(|| {
        RuntimeError::new(format!("{t} is outside the times that can be written"))
    })?;
    Ok(moment.with_timezone(&tz).naive_local())
}

/// The instant of a wall-clock time in a zone, with the daylight-saving rules applied. An ambiguous
/// time (clocks going back) takes the first occurrence; a nonexistent one (clocks going forward) is
/// an error, because the program cannot know which of the two instants the caller meant.
fn time_from_local(naive: chrono::NaiveDateTime, tz: chrono_tz::Tz) -> Result<f64, RuntimeError> {
    use chrono::LocalResult;
    let moment = match tz.from_local_datetime(&naive) {
        LocalResult::Single(dt) => dt,
        LocalResult::Ambiguous(first, _) => first,
        LocalResult::None => {
            return err(format!(
                "{} does not exist in this time zone (the clocks go forward there)",
                naive.format("%Y-%m-%dT%H:%M:%S")
            ));
        }
    };
    Ok(moment.timestamp_micros() as f64 / 1e6)
}

/// The seconds of a `Duration` argument to one of its methods.
fn want_duration(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Native(Native::Duration(s)) => Ok(*s),
        other => err(format!("expected a Duration, found {}", other.type_name())),
    }
}

/// `Some(text)` or `None`, as a value.
fn optional_text(text: Option<String>) -> Value {
    match text {
        Some(t) => Value::some(Value::str(t)),
        None => Value::none(),
    }
}

/// The natural logarithm of |gamma(x)|: the Lanczos approximation (g = 7, 9 terms), good to about 1e-14 for
/// `x` of 0.5 or more, and the reflection formula below that. The poles (0 and the negative whole numbers) are `inf`.
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 && x == x.floor() {
        return f64::INFINITY;
    }
    if x < 0.5 {
        // gamma(x) * gamma(1 - x) = pi / sin(pi x)
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin().abs()).ln()
            - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The digamma function: the reflection formula for a negative `x`, the recurrence
/// `digamma(x) = digamma(x + 1) - 1 / x` up to 10, and the asymptotic series above. The poles are `NaN`.
pub(crate) fn digamma(x: f64) -> f64 {
    if x.is_nan() || (x <= 0.0 && x == x.floor()) {
        return f64::NAN;
    }
    if x < 0.0 {
        // digamma(1 - x) - digamma(x) = pi / tan(pi x)
        return digamma(1.0 - x) - std::f64::consts::PI / (std::f64::consts::PI * x).tan();
    }
    let (mut x, mut shift) = (x, 0.0);
    while x < 10.0 {
        shift -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let series = inv2
        * (1.0 / 12.0
            - inv2
                * (1.0 / 120.0
                    - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 * (1.0 / 132.0)))));
    shift + x.ln() - 0.5 * inv - series
}

/// Directories made by `std.fs.temp_dir` and `temp_file`, removed when the process exits.
static TEMP_PATHS: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());
static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct CleanupTemp;

impl Drop for CleanupTemp {
    fn drop(&mut self) {
        let Ok(paths) = TEMP_PATHS.lock() else { return };
        for path in paths.iter().rev() {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

static CLEANUP_TEMP: CleanupTemp = CleanupTemp;

/// Makes a fresh directory under the system's temporary directory and remembers it for cleanup.
fn fresh_temp_dir() -> std::io::Result<std::path::PathBuf> {
    let _ = &CLEANUP_TEMP;
    let n = TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("telvax-{}-{}", std::process::id(), n));
    std::fs::create_dir(&path)?;
    TEMP_PATHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(path.clone());
    Ok(path)
}

fn fs_result<T>(r: std::io::Result<T>, what: String, f: impl FnOnce(T) -> Value) -> Value {
    match r {
        Ok(v) => Value::Ok(Box::new(f(v))),
        Err(e) => Value::Err(Box::new(Value::str(format!("{what}: {e}")))),
    }
}

#[cfg(unix)]
fn permissions_text(p: &std::fs::Permissions) -> String {
    use std::os::unix::fs::PermissionsExt;
    format!("{:o}", p.mode() & 0o777)
}

#[cfg(not(unix))]
fn permissions_text(p: &std::fs::Permissions) -> String {
    if p.readonly() {
        "read-only"
    } else {
        "writable"
    }
    .to_string()
}

/// Drops `.` and resolves `..` without touching the disk.
fn normalize_path(path: &std::path::Path) -> std::path::PathBuf {
    let mut out = std::path::PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        std::path::PathBuf::from(".")
    } else {
        out
    }
}

/// The directory before the first wildcard, used as the root of a `glob` search.
fn glob_base(pattern: &str) -> std::path::PathBuf {
    let mut base = std::path::PathBuf::new();
    for part in std::path::Path::new(pattern).components() {
        let name = part.as_os_str().to_string_lossy();
        if name.contains('*') || name.contains('?') {
            break;
        }
        base.push(part.as_os_str());
    }
    if base.as_os_str().is_empty() {
        std::path::PathBuf::from(".")
    } else {
        base
    }
}

/// `*` and `?` never cross a `/`; `**` does. A recursive matcher is enough for a glob short enough
/// to be typed by a person.
fn glob_match(pattern: &[char], path: &[char]) -> bool {
    match pattern.first() {
        None => path.is_empty(),
        Some('*') if pattern.get(1) == Some(&'*') => {
            (0..=path.len()).any(|i| glob_match(&pattern[2..], &path[i..]))
        }
        Some('*') => (0..=path.len())
            .take_while(|&i| i == 0 || path.get(i - 1) != Some(&'/'))
            .any(|i| glob_match(&pattern[1..], &path[i..])),
        Some('?') => !path.is_empty() && path[0] != '/' && glob_match(&pattern[1..], &path[1..]),
        Some(c) => !path.is_empty() && path[0] == *c && glob_match(&pattern[1..], &path[1..]),
    }
}

/// Every entry under `dir`, directories included, as `prefix/name/...` (links are not followed).
fn glob_walk(dir: &std::path::Path, prefix: &str, out: &mut Vec<String>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let shown = format!("{}/{name}", prefix.trim_end_matches('/'));
        let is_dir = entry.file_type()?.is_dir();
        out.push(shown.clone());
        if is_dir {
            glob_walk(&entry.path(), &shown, out)?;
        }
    }
    Ok(())
}

/// The names in a directory, sorted.
fn list_dir(path: &str) -> std::io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(path)? {
        names.push(entry?.file_name().to_string_lossy().into_owned());
    }
    names.sort();
    Ok(names)
}

/// The files under `dir`, as `prefix/name/...`. A link to a directory is listed as a file, not followed,
/// so a loop of links cannot make it run for ever.
fn walk_dir(dir: &std::path::Path, prefix: &str, out: &mut Vec<String>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let shown = format!("{}/{name}", prefix.trim_end_matches('/'));
        if entry.file_type()?.is_dir() {
            walk_dir(&entry.path(), &shown, out)?;
        } else {
            out.push(shown);
        }
    }
    Ok(())
}

/// A JSON value as an `std.json.Value`.
fn json_value(j: &serde_json::Value) -> Value {
    Value::Native(Native::Json(Arc::new(j.clone())))
}

/// The methods of `std.json.Value`.
fn json_method(j: &serde_json::Value, name: &str, args: &[Value]) -> Res {
    use serde_json::Value as J;
    let opt = |v: Option<Value>| match v {
        Some(v) => Value::some(v),
        None => Value::none(),
    };
    Ok(match name {
        "get" => {
            let key = want_str(&args[0])?;
            opt(j.as_object().and_then(|o| o.get(&*key)).map(json_value))
        }
        "at" => {
            let i = want_i64(&args[0])?;
            opt(j
                .as_array()
                .and_then(|a| usize::try_from(i).ok().and_then(|i| a.get(i)))
                .map(json_value))
        }
        "as_text" => opt(j.as_str().map(Value::str)),
        "as_float" => opt(j.as_f64().map(Value::Float)),
        "as_int" => opt(match j {
            J::Number(n) => n.as_i64().or_else(|| {
                n.as_f64()
                    .filter(|f| f.fract() == 0.0 && f.abs() < 9.007_199_254_740_992e15)
                    .map(|f| f as i64)
            }),
            _ => None,
        }
        .map(Value::Int)),
        "as_bool" => opt(j.as_bool().map(Value::Bool)),
        "is_null" => Value::Bool(j.is_null()),
        "kind" => Value::str(match j {
            J::Null => "null",
            J::Bool(_) => "bool",
            J::Number(_) => "number",
            J::String(_) => "text",
            J::Array(_) => "list",
            J::Object(_) => "object",
        }),
        "keys" => Value::vec(
            j.as_object()
                .map(|o| o.keys().map(|k| Value::str(k.as_str())).collect())
                .unwrap_or_default(),
        ),
        "values" => Value::vec(match j {
            J::Array(a) => a.iter().map(json_value).collect(),
            J::Object(o) => o.values().map(json_value).collect(),
            _ => Vec::new(),
        }),
        "len" => Value::Int(match j {
            J::Array(a) => a.len() as i64,
            J::Object(o) => o.len() as i64,
            J::String(s) => s.chars().count() as i64,
            _ => 0,
        }),
        _ => return err(format!("Value has no method `{name}`")),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn list_slice_method_uses_the_same_bounds_as_std_iter_slice() {
        let xs = Value::vec(vec![
            Value::Int(10),
            Value::Int(20),
            Value::Int(30),
            Value::Int(40),
        ]);
        let got = super::call_method(
            &xs,
            "slice",
            vec![Value::Int(1), Value::Int(3)].into(),
            None,
        )
        .unwrap();
        assert_eq!(got.to_json(), serde_json::json!([20, 30]));
        // Negative indices count from the end, as in `std.iter.slice`.
        let got = super::call_method(
            &xs,
            "slice",
            vec![Value::Int(-2), Value::Int(-1)].into(),
            None,
        )
        .unwrap();
        assert_eq!(got.to_json(), serde_json::json!([30]));
    }

    #[test]
    fn a_log_line_in_a_request_has_its_trace_and_request_ids() {
        let mut outside = vec![("k".to_string(), "v".to_string())];
        add_trace_fields(&mut outside);
        assert_eq!(outside.len(), 1, "no request, nothing added");
        let ctx = crate::trace::TraceContext::from_headers(&[
            (
                "traceparent".into(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".into(),
            ),
            ("x-request-id".into(), "req-7".into()),
        ]);
        let fields = crate::trace::with_context(ctx, || {
            let mut f = vec![("request_id".to_string(), "mine".to_string())];
            add_trace_fields(&mut f);
            f
        });
        // The program's own field of the same name stays.
        assert_eq!(
            fields,
            [
                ("request_id".to_string(), "mine".to_string()),
                (
                    "trace_id".to_string(),
                    "4bf92f3577b34da6a3ce929d0e0e4736".to_string()
                ),
            ]
        );
    }

    #[test]
    fn a_log_line_is_json_or_text_and_keeps_its_own_keys() {
        let fields = vec![
            ("entries".to_string(), "12".to_string()),
            ("level".to_string(), "fake".to_string()),
        ];
        let json: serde_json::Value = serde_json::from_str(&super::log_line(
            true,
            "info",
            "cache cleared",
            &fields,
            "2026-10-19T00:00:00.000Z",
        ))
        .unwrap();
        assert_eq!(json["level"], "info");
        assert_eq!(json["message"], "cache cleared");
        assert_eq!(json["entries"], "12");
        assert_eq!(json["ts"], "2026-10-19T00:00:00.000Z");
        assert_eq!(
            super::log_line(false, "warn", "cache cleared", &fields, ""),
            "warn cache cleared entries=12"
        );
    }

    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    /// The checker's table of std functions and the runtime's implementations are written apart
    /// and must agree: a function the checker accepts has to exist when the program runs.
    #[test]
    fn every_std_function_the_checker_accepts_is_implemented() {
        let interp = Interp::new(telvax_hir::hir::Program::default()).expect("an empty program");
        // Called with no arguments, a function that exists complains about them or panics on the
        // missing one; only a function the runtime does not know says it is not implemented.
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let mut missing = Vec::new();
        let mut checked = 0;
        for path in telvax_hir::stdlib::function_paths() {
            checked += 1;
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                call_function(&interp, path, Default::default(), &Ty::Unknown)
            }));
            if let Ok(Err(e)) = outcome
                && e.to_string().contains("is not implemented by the runtime")
            {
                missing.push(path);
            }
        }
        std::panic::set_hook(previous);
        assert!(checked > 50, "only {checked} std functions were listed");
        assert!(
            missing.is_empty(),
            "the checker accepts these std functions but the runtime has no code for them: {missing:#?}"
        );
    }

    #[test]
    fn a_function_the_checker_does_not_know_is_reported_as_missing() {
        // The test above relies on this message; keep it honest.
        let interp = Interp::new(telvax_hir::hir::Program::default()).unwrap();
        let e = call_function(
            &interp,
            "std::nowhere::nothing",
            Default::default(),
            &Ty::Unknown,
        )
        .expect_err("no such function");
        assert!(e.to_string().contains("is not implemented by the runtime"));
        let e = call_function(
            &interp,
            "std::tensor::nothing",
            Default::default(),
            &Ty::Unknown,
        );
        assert!(e.is_err());
    }

    #[test]
    fn gamma_and_digamma_match_known_values() {
        let close = |got: f64, want: f64| {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{got} vs {want}"
            );
        };
        // ln_gamma: ln((n - 1)!) for a whole number, and gamma(1/2) = sqrt(pi).
        close(ln_gamma(1.0), 0.0);
        close(ln_gamma(2.0), 0.0);
        close(ln_gamma(5.0), 24f64.ln());
        close(ln_gamma(10.0), 362_880f64.ln());
        close(ln_gamma(0.5), std::f64::consts::PI.sqrt().ln());
        // The reflection: gamma(-1/2) = -2 sqrt(pi), and the logarithm is of the absolute value.
        close(ln_gamma(-0.5), (2.0 * std::f64::consts::PI.sqrt()).ln());
        // Large arguments do not overflow, as gamma(171) already would: ln(170!) = 706.5730622...
        close(ln_gamma(171.0), 706.573_062_245_787_5);
        close(ln_gamma(1e6), 12_815_504.569_147_611);
        assert_eq!(ln_gamma(0.0), f64::INFINITY);
        assert_eq!(ln_gamma(-3.0), f64::INFINITY);
        assert!(ln_gamma(f64::NAN).is_nan());
        // digamma(1) = -euler_gamma, digamma(n + 1) = digamma(n) + 1/n, digamma(1/2) = -euler_gamma - 2 ln 2.
        let euler = 0.577_215_664_901_532_9;
        close(digamma(1.0), -euler);
        close(digamma(2.0), 1.0 - euler);
        close(digamma(3.0), 1.5 - euler);
        close(digamma(0.5), -euler - 2.0 * 2f64.ln());
        close(digamma(100.0), 4.600_161_852_738_087);
        // The reflection for a negative argument: digamma(-1/2) = digamma(1/2) + pi * tan(pi/2)... = 0.03648997...
        close(digamma(-0.5), 0.036_489_973_978_576_52);
        assert!(digamma(0.0).is_nan() && digamma(-2.0).is_nan() && digamma(f64::NAN).is_nan());
    }

    #[test]
    fn io_needs_its_capability() {
        use crate::{Capability, Caps};
        let none =
            Interp::with_caps(telvax_hir::hir::Program::default(), false, Caps::NONE).unwrap();
        let path = Value::str("/tmp/telvax-caps-test");
        for function in ["std::fs::exists", "std::fs::read", "std::table::read_csv"] {
            let e = call_function(&none, function, vec![path.clone()].into(), &Ty::Unknown)
                .expect_err(function);
            assert!(e.to_string().contains("`fs.read` capability"), "{e}");
        }
        let e = call_function(
            &none,
            "std::env::get",
            vec![Value::str("HOME")].into(),
            &Ty::Unknown,
        )
        .expect_err("env");
        assert!(e.to_string().contains("--allow env"), "{e}");
        // What touches nothing outside the program is never refused, and neither is a client of
        // the offline stand-ins.
        assert!(
            call_function(
                &none,
                "std::math::abs",
                vec![Value::Int(-1)].into(),
                &Ty::Unknown
            )
            .is_ok()
        );
        assert!(none.require("std::ai::llm::OpenAIClient::new").is_ok());
        let only_read = Caps::parse("fs.read").unwrap();
        let some =
            Interp::with_caps(telvax_hir::hir::Program::default(), false, only_read).unwrap();
        assert!(some.require("std::fs::read").is_ok());
        let e = some.require("std::fs::write").unwrap_err();
        assert!(e.to_string().contains("`fs.write`"), "{e}");
        assert!(only_read.allows(Capability::FsRead));
        // The listing reads, the others write, and `copy` does both.
        assert!(some.require("std::fs::list_dir").is_ok() && some.require("std::fs::walk").is_ok());
        for function in ["std::fs::create_dir", "std::fs::remove", "std::fs::copy"] {
            let e = some.require(function).unwrap_err();
            assert!(e.to_string().contains("`fs.write`"), "{function}: {e}");
        }
        // A request of the HTTP client goes out live or not, so it needs `net` even when the stand-ins do not.
        let e = none.require("std::http::client::get").unwrap_err();
        assert!(e.to_string().contains("`net` capability"), "{e}");
        assert!(none.require("std::http::client::post").is_err());
        let net = Caps::parse("net").unwrap();
        let some_net = Interp::with_caps(telvax_hir::hir::Program::default(), false, net).unwrap();
        assert!(some_net.require("std::http::client::put").is_ok());
        // The bytes of a file follow the text ones.
        assert!(some.require("std::fs::read_bytes").is_ok());
        let e = some.require("std::fs::write_bytes").unwrap_err();
        assert!(e.to_string().contains("`fs.write`"), "{e}");
        let only_write = Caps::parse("fs.write").unwrap();
        let some =
            Interp::with_caps(telvax_hir::hir::Program::default(), false, only_write).unwrap();
        let e = some.require("std::fs::copy").unwrap_err();
        assert!(e.to_string().contains("`fs.read`"), "{e}");
        assert!(some.require("std::fs::create_dir").is_ok());
    }

    #[test]
    fn model_save_method_and_std_function_share_bytes_and_errors() {
        let dir = std::env::temp_dir().join(format!("telvax-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("method.tvmodel");
        let b = dir.join("std.tvmodel");
        let value = Value::vec(vec![Value::Float(1.0), Value::Float(2.0)]);
        let via_helper = model_save_value(&value, a.to_str().unwrap());
        let interp = Interp::new(telvax_hir::hir::Program::default()).unwrap();
        let via_std = call_function(
            &interp,
            "std::model::save",
            vec![value.clone(), Value::str(b.to_str().unwrap())].into(),
            &Ty::Result(Box::new(Ty::Unit), Box::new(Ty::str())),
        )
        .unwrap();
        assert_eq!(via_helper.to_json(), via_std.to_json());
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        // An unsavable value gives the same error from both.
        let map = Value::map(vec![(MapKey::Str("x".into()), Value::Int(1))]);
        let e1 = model_save_value(&map, a.to_str().unwrap()).to_json();
        let e2 = call_function(
            &interp,
            "std::model::save",
            vec![map, Value::str(b.to_str().unwrap())].into(),
            &Ty::Result(Box::new(Ty::Unit), Box::new(Ty::str())),
        )
        .unwrap()
        .to_json();
        assert_eq!(e1, e2);
    }
    /// Float keys order finite values with `-0.0 == 0.0` and NaN last; Option keys sort nulls last.
    #[test]
    fn sort_key_order_handles_signed_zeros_nan_and_nulls() {
        use std::cmp::Ordering;
        assert_eq!(float_key_cmp(-0.0, 0.0), Ordering::Equal);
        assert_eq!(float_key_cmp(0.0, -0.0), Ordering::Equal);
        assert_eq!(float_key_cmp(-1.0, -0.0), Ordering::Less);
        assert_eq!(float_key_cmp(f64::NAN, f64::INFINITY), Ordering::Greater);
        assert_eq!(float_key_cmp(1.0, f64::NAN), Ordering::Less);
        assert_eq!(
            value_cmp(&Value::none(), &Value::Float(1.0)).unwrap(),
            Ordering::Greater
        );
        assert_eq!(
            value_cmp(&Value::Float(1.0), &Value::none()).unwrap(),
            Ordering::Less
        );
        assert_eq!(
            value_cmp(&Value::none(), &Value::none()).unwrap(),
            Ordering::Equal
        );
        assert_eq!(
            value_cmp(
                &Value::some(Value::Float(1.0)),
                &Value::some(Value::Float(2.0))
            )
            .unwrap(),
            Ordering::Less
        );
    }
}
