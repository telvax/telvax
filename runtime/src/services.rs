//! Real backends for the std AI services: Ollama embeddings, OpenAI-compatible chat completions
//! and pgvector. Enabled with `Interp::set_live(true)` (`telvax serve --live`).

use std::collections::HashSet;
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{Value as Json, json};

use crate::interp::RuntimeError;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build()
        .into()
}

/// Sends `body` as JSON and returns the decoded JSON reply, turning HTTP errors into messages.
fn post_json(url: &str, bearer: Option<&str>, body: &Json) -> Result<Json, RuntimeError> {
    use crate::trace::AttrValue::Text;
    crate::trace::client_span(
        "POST",
        vec![
            ("http.request.method".into(), Text("POST".into())),
            ("url.full".into(), Text(url.to_string())),
        ],
        || post_json_now(url, bearer, body),
    )
}

fn post_json_now(url: &str, bearer: Option<&str>, body: &Json) -> Result<Json, RuntimeError> {
    let mut req = agent().post(url);
    if let Some(key) = bearer {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut resp = req
        .send_json(body)
        .map_err(|e| RuntimeError::new(format!("request to {url} failed: {e}")))?;
    let status = resp.status().as_u16();
    let reply: Json = resp.body_mut().read_json().map_err(|e| {
        RuntimeError::new(format!(
            "{url} returned an unreadable reply (HTTP {status}): {e}"
        ))
    })?;
    if !(200..300).contains(&status) {
        let detail = reply["error"]["message"]
            .as_str()
            .or_else(|| reply["error"].as_str())
            .unwrap_or("no details");
        return err(format!("{url} answered HTTP {status}: {detail}"));
    }
    Ok(reply)
}

/// `POST {host}/api/embed` (Ollama). The reply must have exactly `dim` numbers.
pub(crate) fn ollama_embed(
    host: &str,
    model: &str,
    text: &str,
    dim: usize,
) -> Result<Vec<f32>, RuntimeError> {
    let reply = post_json(
        &format!("{}/api/embed", host.trim_end_matches('/')),
        None,
        &json!({ "model": model, "input": text }),
    )?;
    let vector = reply["embeddings"][0]
        .as_array()
        .ok_or_else(|| RuntimeError::new("Ollama reply has no `embeddings[0]`"))?;
    let out: Vec<f32> = vector
        .iter()
        .filter_map(|x| x.as_f64())
        .map(|x| x as f32)
        .collect();
    if out.len() != vector.len() {
        return err("Ollama returned non-numeric embedding values");
    }
    if out.len() != dim {
        return err(format!(
            "model `{model}` returned {} dimensions but the type requires {dim}",
            out.len()
        ));
    }
    Ok(out)
}

/// `POST {base}/chat/completions` (OpenAI and compatible servers).
pub(crate) fn openai_complete(
    base: &str,
    key: &str,
    model: &str,
    prompt: &str,
) -> Result<String, RuntimeError> {
    let reply = post_json(
        &format!("{}/chat/completions", base.trim_end_matches('/')),
        Some(key),
        &json!({ "model": model, "messages": [{ "role": "user", "content": prompt }] }),
    )?;
    reply["choices"][0]["message"]["content"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| RuntimeError::new("completion reply has no `choices[0].message.content`"))
}

impl std::fmt::Display for crate::value::LlmErrorVal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

fn llm_error(kind: &str, message: impl Into<String>) -> crate::value::LlmErrorVal {
    crate::value::LlmErrorVal {
        kind: kind.into(),
        message: message.into(),
        retry_after: None,
    }
}

/// The body of `POST /chat/completions`: the system prompt first, then the messages, and the options.
fn chat_body(
    model: &str,
    messages: &[(String, String)],
    o: &crate::value::ChatOptions,
    stream: bool,
) -> Json {
    let mut all = Vec::new();
    if let Some(system) = &o.system {
        all.push(json!({"role": "system", "content": system}));
    }
    for (role, content) in messages {
        all.push(json!({"role": role, "content": content}));
    }
    let mut body = json!({"model": model, "messages": all});
    if let Some(t) = o.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(n) = o.max_tokens {
        body["max_tokens"] = json!(n);
    }
    if !o.stop.is_empty() {
        body["stop"] = json!(o.stop);
    }
    if !o.tools.is_empty() {
        body["tools"] = json!(o.tools);
    }
    if let Some(choice) = &o.tool_choice {
        body["tool_choice"] = json!(choice);
    }
    if let Some(format) = &o.response_format {
        body["response_format"] = format.clone();
    }
    if stream {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
    }
    body
}

/// What an error answer of an OpenAI-compatible server means: the status, its `retry-after`, and the `error` object.
fn classify(status: u16, retry_after: Option<&str>, reply: &Json) -> crate::value::LlmErrorVal {
    let message = reply["error"]["message"]
        .as_str()
        .or_else(|| reply["error"].as_str())
        .unwrap_or("no details")
        .to_string();
    let code = reply["error"]["code"].as_str().unwrap_or("");
    let kind = match status {
        401 | 403 => "invalid_key",
        404 => "model_not_found",
        429 => "rate_limit",
        400 if code.contains("content_filter") || code.contains("content_policy") => "refused",
        400..=499 => "bad_request",
        _ => "server",
    };
    crate::value::LlmErrorVal {
        kind: kind.into(),
        message: format!("HTTP {status}: {message}"),
        retry_after: retry_after.and_then(|v| v.trim().parse::<f64>().ok()),
    }
}

/// Agente `ureq` compartilhado com pool de conexões/keep-alive (#706). Criar um agente por
/// chamada fechava o socket a cada request e cobrava TCP/TLS handshake novamente no gateway
/// e no `std.http.client` contra GCP/LLM.
static HTTP_AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
static CHAT_AGENT: std::sync::OnceLock<(u64, ureq::Agent)> = std::sync::OnceLock::new();

pub(crate) fn shared_http_agent() -> &'static ureq::Agent {
    HTTP_AGENT.get_or_init(|| {
        let timeout = std::env::var("TELVAX_HTTP_TIMEOUT_SECONDS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(30);
        let redirects = std::env::var("TELVAX_HTTP_MAX_REDIRECTS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        let max_idle = std::env::var("TELVAX_HTTP_MAX_IDLE_CONNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64);
        let idle_age = std::env::var("TELVAX_HTTP_IDLE_AGE_SECONDS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(90);
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(timeout)))
            .max_redirects(redirects)
            .max_idle_connections(max_idle)
            .max_idle_age(Duration::from_secs(idle_age))
            .http_status_as_error(false)
            .build()
            .into()
    })
}

fn chat_agent(seconds: u64) -> ureq::Agent {
    let (cached_secs, agent) = CHAT_AGENT.get_or_init(|| {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(seconds)))
            .http_status_as_error(false)
            .build()
            .into();
        (seconds, agent)
    });
    if *cached_secs == seconds {
        agent.clone()
    } else {
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(seconds)))
            .http_status_as_error(false)
            .build()
            .into()
    }
}

fn transport(e: ureq::Error) -> crate::value::LlmErrorVal {
    match e {
        ureq::Error::Timeout(_) => llm_error("timeout", "the model did not answer in time"),
        other => llm_error("network", other.to_string()),
    }
}

type ChatResult = Result<crate::value::LlmReplyVal, crate::value::LlmErrorVal>;

fn send_chat(
    base: &str,
    key: &str,
    body: &Json,
    seconds: u64,
) -> Result<ureq::http::Response<ureq::Body>, crate::value::LlmErrorVal> {
    if key.is_empty() {
        return Err(llm_error(
            "invalid_key",
            "no API key: set OPENAI_API_KEY or give one with `client.with_key(key)`",
        ));
    }
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    let mut res = chat_agent(seconds)
        .post(&url)
        .header("Authorization", &format!("Bearer {key}"))
        .send_json(body)
        .map_err(transport)?;
    let status = res.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(res);
    }
    let retry = res
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let reply: Json = res.body_mut().read_json().unwrap_or(Json::Null);
    Err(classify(status, retry.as_deref(), &reply))
}

/// A refusal is an answer whose reason to stop is the content filter.
fn finish(
    text: String,
    stop: String,
    input: i64,
    output: i64,
    tool_calls: Vec<Json>,
) -> ChatResult {
    if stop == "content_filter" {
        return Err(llm_error(
            "refused",
            "the model refused to answer (content filter)",
        ));
    }
    Ok(crate::value::LlmReplyVal {
        text,
        stop_reason: stop,
        input_tokens: input,
        output_tokens: output,
        tool_calls,
    })
}

/// `POST {base}/chat/completions` with the messages: the whole answer.
pub(crate) fn openai_chat(
    base: &str,
    key: &str,
    model: &str,
    messages: &[(String, String)],
    options: &crate::value::ChatOptions,
) -> ChatResult {
    use crate::trace::AttrValue::Text;
    crate::trace::client_span(
        "chat",
        vec![("gen_ai.request.model".into(), Text(model.to_string()))],
        || {
            let mut res = send_chat(base, key, &chat_body(model, messages, options, false), 120)?;
            let reply: Json = res
                .body_mut()
                .read_json()
                .map_err(|e| llm_error("server", format!("an unreadable answer: {e}")))?;
            let choice = &reply["choices"][0];
            let tool_calls = choice["message"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let stop = choice["finish_reason"]
                .as_str()
                .unwrap_or(if tool_calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                })
                .to_string();
            finish(
                choice["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string(),
                stop,
                reply["usage"]["prompt_tokens"].as_i64().unwrap_or(0),
                reply["usage"]["completion_tokens"].as_i64().unwrap_or(0),
                tool_calls,
            )
        },
    )
}

/// The same request with `stream: true`: `on_delta` gets each piece of the answer as it comes (server-sent events,
/// `data: {...}` lines until `data: [DONE]`), and the whole answer is given at the end. `on_delta` failing stops it.
pub(crate) fn openai_stream(
    base: &str,
    key: &str,
    model: &str,
    messages: &[(String, String)],
    options: &crate::value::ChatOptions,
    on_delta: &mut dyn FnMut(&str) -> Result<(), String>,
) -> ChatResult {
    use std::io::BufRead;
    let mut res = send_chat(base, key, &chat_body(model, messages, options, true), 600)?;
    let reader = std::io::BufReader::new(res.body_mut().as_reader());
    let (mut text, mut stop, mut input, mut output) = (String::new(), String::from("stop"), 0, 0);
    for line in reader.lines() {
        let line = line.map_err(|e| llm_error("network", e.to_string()))?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let Ok(chunk) = serde_json::from_str::<Json>(data) else {
            continue;
        };
        if let Some(piece) = chunk["choices"][0]["delta"]["content"].as_str()
            && !piece.is_empty()
        {
            text.push_str(piece);
            on_delta(piece).map_err(|e| llm_error("bad_request", e))?;
        }
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            stop = reason.to_string();
        }
        if let Some(n) = chunk["usage"]["prompt_tokens"].as_i64() {
            input = n;
        }
        if let Some(n) = chunk["usage"]["completion_tokens"].as_i64() {
            output = n;
        }
    }
    finish(text, stop, input, output, Vec::new())
}

/// One pgvector connection; each collection is a table `(id, text, embedding vector(dim))`.
pub struct PgStore {
    client: Mutex<postgres::Client>,
    ready: Mutex<HashSet<String>>,
    dim: usize,
}

impl std::fmt::Debug for PgStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PgStore")
    }
}

/// Collection names become table names, so only plain identifiers are accepted.
fn table_name(collection: &str) -> Result<&str, RuntimeError> {
    let ok = !collection.is_empty()
        && collection.len() <= 63
        && collection
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !collection.starts_with(|c: char| c.is_ascii_digit());
    if ok {
        Ok(collection)
    } else {
        err(format!(
            "`{collection}` is not a valid collection name (letters, digits and `_` only)"
        ))
    }
}

fn vector_literal(v: &[f32]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",")
    )
}

impl PgStore {
    pub(crate) fn connect(url: &str, dim: usize) -> Result<Self, RuntimeError> {
        let mut client = postgres::Client::connect(url, postgres::NoTls)
            .map_err(|e| RuntimeError::new(format!("cannot connect to PostgreSQL: {e}")))?;
        client
            .batch_execute("CREATE EXTENSION IF NOT EXISTS vector")
            .map_err(|e| {
                RuntimeError::new(format!("the pgvector extension is not available: {e}"))
            })?;
        Ok(Self {
            client: Mutex::new(client),
            ready: Mutex::new(HashSet::new()),
            dim,
        })
    }

    fn ensure(&self, client: &mut postgres::Client, table: &str) -> Result<(), RuntimeError> {
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        if ready.contains(table) {
            return Ok(());
        }
        client
            .batch_execute(&format!(
                "CREATE TABLE IF NOT EXISTS \"{table}\" (id text PRIMARY KEY, text text NOT NULL, embedding vector({}) NOT NULL)",
                self.dim
            ))
            .map_err(|e| RuntimeError::new(format!("cannot create table `{table}`: {e}")))?;
        ready.insert(table.to_string());
        Ok(())
    }

    pub(crate) fn insert(
        &self,
        collection: &str,
        id: &str,
        text: &str,
        vector: &[f32],
    ) -> Result<(), RuntimeError> {
        let table = table_name(collection)?;
        if vector.len() != self.dim {
            return err(format!(
                "vectors must have {} dimensions, got {}",
                self.dim,
                vector.len()
            ));
        }
        let mut client = self.client.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure(&mut client, table)?;
        client
            .execute(
                &format!(
                    "INSERT INTO \"{table}\" (id, text, embedding) VALUES ($1, $2, $3::text::vector) \
                     ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding"
                ),
                &[&id, &text, &vector_literal(vector)],
            )
            .map(|_| ())
            .map_err(|e| RuntimeError::new(format!("insert failed: {e}")))
    }

    /// Nearest neighbours by cosine distance, as `(id, text, similarity)`.
    pub(crate) fn search(
        &self,
        collection: &str,
        vector: &[f32],
        limit: usize,
    ) -> Result<Vec<(String, String, f64)>, RuntimeError> {
        let table = table_name(collection)?;
        let mut client = self.client.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure(&mut client, table)?;
        let rows = client
            .query(
                &format!(
                    "SELECT id, text, (1 - (embedding <=> $1::text::vector))::float8 AS score FROM \"{table}\" \
                     ORDER BY embedding <=> $1::text::vector, id LIMIT $2::bigint"
                ),
                &[&vector_literal(vector), &(limit as i64)],
            )
            .map_err(|e| RuntimeError::new(format!("search failed: {e}")))?;
        Ok(rows
            .iter()
            .map(|r| (r.get(0), r.get(1), r.get(2)))
            .collect())
    }
}

// ---- SQL on PostgreSQL --------------------------------------------------------------------

use postgres::types::{IsNull, ToSql, Type, to_sql_checked};

use crate::value::{PgClient, PgParam};

impl PgParam {
    fn kind(&self) -> &'static str {
        match self {
            PgParam::Null => "None",
            PgParam::Text(_) => "a Text",
            PgParam::Int(_) => "an Int",
            PgParam::Float(_) => "a Float",
            PgParam::Bool(_) => "a Bool",
        }
    }
}

type SqlError = Box<dyn std::error::Error + Sync + Send>;

impl ToSql for PgParam {
    /// Converts to the type the server expects for the place, so an `Int` can fill an `int4`.
    fn to_sql(
        &self,
        ty: &Type,
        out: &mut postgres::types::private::BytesMut,
    ) -> Result<IsNull, SqlError> {
        match (self, ty) {
            (PgParam::Null, _) => Ok(IsNull::Yes),
            (PgParam::Int(i), &Type::INT2) => i16::try_from(*i)?.to_sql(ty, out),
            (PgParam::Int(i), &Type::INT4) => i32::try_from(*i)?.to_sql(ty, out),
            (PgParam::Int(i), &Type::INT8) => i.to_sql(ty, out),
            (PgParam::Int(i), &Type::FLOAT4) => (*i as f32).to_sql(ty, out),
            (PgParam::Int(i), &Type::FLOAT8) => (*i as f64).to_sql(ty, out),
            (PgParam::Float(x), &Type::FLOAT4) => (*x as f32).to_sql(ty, out),
            (PgParam::Float(x), &Type::FLOAT8) => x.to_sql(ty, out),
            (PgParam::Bool(b), &Type::BOOL) => b.to_sql(ty, out),
            (PgParam::Text(s), &Type::TEXT | &Type::VARCHAR | &Type::BPCHAR | &Type::NAME) => {
                s.as_str().to_sql(ty, out)
            }
            (PgParam::Text(s), &Type::JSON | &Type::JSONB) => {
                serde_json::from_str::<Json>(s)
                    .map_err(|e| format!("not valid JSON: {e}"))?
                    .to_sql(ty, out)
            }
            (other, ty) => Err(format!(
                "cannot use {} where the server expects `{ty}`; cast it in the SQL, such as `$1::text`",
                other.kind()
            )
            .into()),
        }
    }

    fn accepts(_: &Type) -> bool {
        true
    }

    to_sql_checked!();
}

/// One column of a row as JSON; `json` and `jsonb` become the text of the document.
fn column_json(row: &postgres::Row, i: usize) -> Result<Json, String> {
    let column = &row.columns()[i];
    let ty = column.type_();
    let fail = |e: postgres::Error| format!("cannot read column `{}`: {e}", column.name());
    Ok(match *ty {
        Type::BOOL => row
            .try_get::<_, Option<bool>>(i)
            .map_err(fail)?
            .map_or(Json::Null, Json::from),
        Type::INT2 => row
            .try_get::<_, Option<i16>>(i)
            .map_err(fail)?
            .map_or(Json::Null, Json::from),
        Type::INT4 => row
            .try_get::<_, Option<i32>>(i)
            .map_err(fail)?
            .map_or(Json::Null, Json::from),
        Type::INT8 => row
            .try_get::<_, Option<i64>>(i)
            .map_err(fail)?
            .map_or(Json::Null, Json::from),
        Type::FLOAT4 => row
            .try_get::<_, Option<f32>>(i)
            .map_err(fail)?
            .map_or(Json::Null, |x| Json::from(f64::from(x))),
        Type::FLOAT8 => row
            .try_get::<_, Option<f64>>(i)
            .map_err(fail)?
            .map_or(Json::Null, Json::from),
        Type::TEXT | Type::VARCHAR | Type::BPCHAR | Type::NAME => row
            .try_get::<_, Option<String>>(i)
            .map_err(fail)?
            .map_or(Json::Null, Json::from),
        Type::JSON | Type::JSONB => row
            .try_get::<_, Option<Json>>(i)
            .map_err(fail)?
            .map_or(Json::Null, |doc| Json::from(doc.to_string())),
        _ => {
            return Err(format!(
                "column `{}` has type `{ty}`, which is not supported; write `{}::text` in the SQL",
                column.name(),
                column.name()
            ));
        }
    })
}

/// What the server said, or what went wrong on the way to it.
fn pg_message(e: &postgres::Error) -> String {
    match e.as_db_error() {
        Some(db) => match db.detail() {
            Some(detail) => format!("{}: {detail}", db.message()),
            None => db.message().to_string(),
        },
        None => match std::error::Error::source(e) {
            Some(cause) => format!("{e}: {cause}"),
            None => e.to_string(),
        },
    }
}

impl PgClient {
    /// Runs `f` on the connection, opening it if there is none. A connection that was lost before
    /// the statement reached the server is opened again once.
    fn with_client<T>(
        &self,
        sql: &str,
        f: impl FnOnce(&mut postgres::Client, &postgres::Statement) -> Result<T, postgres::Error>,
    ) -> Result<T, String> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut attempts = 0;
        loop {
            if conn.is_none() {
                let client = postgres::Client::connect(&self.url, postgres::NoTls)
                    .map_err(|e| format!("cannot connect to PostgreSQL: {e}"))?;
                *conn = Some(client);
            }
            let client = conn.as_mut().expect("just opened");
            match client.prepare(sql) {
                Ok(stmt) => {
                    let out = f(client, &stmt);
                    if out.as_ref().is_err_and(postgres::Error::is_closed) {
                        *conn = None;
                    }
                    return out.map_err(|e| pg_message(&e));
                }
                Err(e) if e.is_closed() && attempts == 0 => {
                    *conn = None;
                    attempts += 1;
                }
                Err(e) => {
                    if e.is_closed() {
                        *conn = None;
                    }
                    return Err(pg_message(&e));
                }
            }
        }
    }

    /// Runs a statement; the number of rows it changed.
    pub(crate) fn execute(&self, sql: &str, params: &[PgParam]) -> Result<i64, String> {
        let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(|p| p as _).collect();
        db_span(sql, || {
            self.with_client(sql, |client, stmt| client.execute(stmt, &refs))
                .map(|n| n as i64)
        })
    }

    /// Runs a query; every row as a JSON object of its columns.
    pub(crate) fn query(&self, sql: &str, params: &[PgParam]) -> Result<Vec<Json>, String> {
        let refs: Vec<&(dyn ToSql + Sync)> = params.iter().map(|p| p as _).collect();
        let rows = db_span(sql, || {
            self.with_client(sql, |client, stmt| client.query(stmt, &refs))
        })?;
        rows.iter()
            .map(|row| {
                let mut object = serde_json::Map::new();
                for (i, column) in row.columns().iter().enumerate() {
                    object.insert(column.name().to_string(), column_json(row, i)?);
                }
                Ok(Json::Object(object))
            })
            .collect()
    }
}

/// A statement to PostgreSQL as a client span: named by its first word (`SELECT`), with the text of the statement
/// (its first 1,000 characters; the parameters are not in it).
fn db_span<T>(sql: &str, call: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    use crate::trace::AttrValue::Text;
    let op = sql
        .split_whitespace()
        .next()
        .unwrap_or("query")
        .to_ascii_uppercase();
    crate::trace::client_span(
        &op,
        vec![
            ("db.system.name".into(), Text("postgresql".into())),
            (
                "db.query.text".into(),
                Text(sql.chars().take(1000).collect()),
            ),
        ],
        call,
    )
}

/// A request of `std.http.client`: the method, the URL, the headers and the body. A redirect is not followed
/// (the reply is the 3xx, with its `location`), a status of 400 or more is a reply and not an error, and the
/// request and the body that is read are bounded.
pub(crate) struct HttpReply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

pub(crate) fn http_request(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
) -> Result<HttpReply, String> {
    const MAX_BODY: u64 = 256 * 1024 * 1024;
    let agent = shared_http_agent();
    let failed = |e: ureq::Error| format!("{method} {url} failed: {e}");
    let mut response = match method {
        "POST" | "PUT" => {
            let mut req = if method == "POST" {
                agent.post(url)
            } else {
                agent.put(url)
            };
            for (k, v) in headers {
                req = req.header(k.as_str(), v.as_str());
            }
            req.send(body.unwrap_or(&[])).map_err(failed)?
        }
        _ => {
            let mut req = match method {
                "HEAD" => agent.head(url),
                "DELETE" => agent.delete(url),
                _ => agent.get(url),
            };
            for (k, v) in headers {
                req = req.header(k.as_str(), v.as_str());
            }
            req.call().map_err(failed)?
        }
    };
    let status = response.status().as_u16();
    let headers = response
        .headers()
        .iter()
        .map(|(k, v)| {
            (
                k.as_str().to_string(),
                String::from_utf8_lossy(v.as_bytes()).into_owned(),
            )
        })
        .collect();
    let body = response
        .body_mut()
        .with_config()
        .limit(MAX_BODY)
        .read_to_vec()
        .map_err(|e| format!("{method} {url}: could not read the body: {e}"))?;
    Ok(HttpReply {
        status,
        headers,
        body,
    })
}
