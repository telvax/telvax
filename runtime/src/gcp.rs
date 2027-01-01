//! `std.gcp`: cadeia ADC (Application Default Credentials) e clientes REST mínimos de
//! GCS e BigQuery para pipelines em nuvem sem chave de service account fixa (#700).
//!
//! Ordem de resolução do token:
//! 1. `GOOGLE_OAUTH_ACCESS_TOKEN` / `ACCESS_TOKEN` (token já emitido, ex.: Workload Identity);
//! 2. `GOOGLE_APPLICATION_CREDENTIALS` (service account JSON → JWT RS256 → `token_uri`);
//! 3. metadata server do GCE/Cloud Run (`Metadata-Flavor: Google`).

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::value::Value;

fn err(msg: impl Into<String>) -> crate::RuntimeError {
    crate::RuntimeError::new(msg)
}

fn ok(v: Value) -> Result<Value, crate::RuntimeError> {
    Ok(Value::Ok(Box::new(v)))
}

fn fail(msg: impl Into<String>) -> Result<Value, crate::RuntimeError> {
    Ok(Value::Err(Box::new(Value::str(msg.into().as_str()))))
}

fn want_usize(v: &Value) -> Result<usize, crate::RuntimeError> {
    match v {
        Value::Int(n) if *n >= 0 => Ok(*n as usize),
        other => Err(err(format!(
            "expected non-negative Int, found {}",
            other.type_name()
        ))),
    }
}

fn want_str(v: &Value) -> Result<String, crate::RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => Err(err(format!("expected Text, found {}", other.type_name()))),
    }
}

fn scopes_of(v: &Value) -> Result<String, crate::RuntimeError> {
    match v {
        Value::Vec(items) => items
            .snapshot()
            .iter()
            .map(|s| want_str(s))
            .collect::<Result<Vec<_>, _>>()
            .map(|xs| xs.join(" ")),
        Value::Str(s) => Ok(s.to_string()),
        _other => Err(err("std.gcp.access_token: scopes must be a List[Text]")),
    }
}

fn http() -> &'static ureq::Agent {
    crate::services::shared_http_agent()
}

fn service_account_token(path: &str, scope: &str) -> Result<String, String> {
    use base64::Engine;
    use ring::signature::{RSA_PKCS1_SHA256, RsaKeyPair};

    let raw = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let sa: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid service account JSON: {e}"))?;
    let email = sa["client_email"].as_str().unwrap_or("");
    let key_pem = sa["private_key"].as_str().unwrap_or("");
    let token_uri = sa["token_uri"]
        .as_str()
        .unwrap_or("https://oauth2.googleapis.com/token");
    if email.is_empty() || key_pem.is_empty() {
        return Err("service account JSON lacks client_email or private_key".into());
    }
    let pem = key_pem
        .lines()
        .filter(|l| !l.starts_with("-----"))
        .collect::<String>();
    let der = base64::engine::general_purpose::STANDARD
        .decode(pem)
        .map_err(|e| format!("invalid private_key PEM: {e}"))?;
    let key = RsaKeyPair::from_pkcs8(&der).map_err(|e| format!("invalid RSA private key: {e}"))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs() as i64;
    let header = serde_json::json!({"alg": "RS256", "typ": "JWT"}).to_string();
    let claims = serde_json::json!({
        "iss": email,
        "scope": scope,
        "aud": token_uri,
        "iat": now,
        "exp": now + 3600,
    })
    .to_string();
    let enc = |s: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(s.as_bytes());
    let signing_input = format!("{}.{}", enc(&header), enc(&claims));
    let mut sig = vec![0u8; key.public().modulus_len()];
    key.sign(
        &RSA_PKCS1_SHA256,
        &ring::rand::SystemRandom::new(),
        signing_input.as_bytes(),
        &mut sig,
    )
    .map_err(|_| "cannot sign the service account JWT".to_string())?;
    let assertion = format!(
        "{signing_input}.{}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&sig)
    );
    let body =
        format!("grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer&assertion={assertion}");
    let res = http()
        .post(token_uri)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(body.as_bytes())
        .map_err(|e| format!("token exchange failed: {e}"))?;
    let status = res.status().as_u16();
    let reply: serde_json::Value = res
        .into_body()
        .read_json()
        .map_err(|e| format!("unreadable token reply: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}: {}", reply["error_description"]));
    }
    reply["access_token"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| "token reply has no access_token".into())
}

/// Exchange an `authorized_user` gcloud ADC file (refresh token) for an access token,
/// caching it until near expiry so many std.gcp calls share one refresh.
fn authorized_user_token(path: &str, scopes: &str) -> Result<String, String> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, (String, std::time::Instant)>>,
    > = std::sync::OnceLock::new();
    let cell = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Some((tok, expires)) = cell.lock().unwrap_or_else(|e| e.into_inner()).get(scopes)
        && std::time::Instant::now() < *expires
    {
        return Ok(tok.clone());
    }
    let raw =
        std::fs::read_to_string(path).map_err(|e| format!("cannot read ADC file {path}: {e}"))?;
    let creds: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid ADC JSON: {e}"))?;
    if creds["type"].as_str() != Some("authorized_user") {
        return Err(format!("ADC file {path} is not authorized_user"));
    }
    let field = |k: &str| creds[k].as_str().unwrap_or("").to_string();
    let body = format!(
        "grant_type=refresh_token&client_id={}&client_secret={}&refresh_token={}",
        field("client_id"),
        field("client_secret"),
        field("refresh_token")
    );
    let body = if scopes.is_empty() {
        body
    } else {
        format!("{body}&scope={}", scopes.replace(' ', "%20"))
    };
    let res = http()
        .post("https://oauth2.googleapis.com/token")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(&body)
        .map_err(|e| format!("ADC refresh failed: {e}"))?;
    let status = res.status().as_u16();
    let reply: serde_json::Value = res
        .into_body()
        .read_json()
        .map_err(|e| format!("unreadable ADC token reply: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!(
            "ADC token endpoint returned HTTP {status}: {}",
            reply["error_description"].as_str().unwrap_or("")
        ));
    }
    let token = reply["access_token"]
        .as_str()
        .ok_or_else(|| "ADC reply has no access_token".to_string())?
        .to_string();
    let ttl = reply["expires_in"]
        .as_u64()
        .unwrap_or(3600)
        .saturating_sub(60);
    cell.lock().unwrap_or_else(|e| e.into_inner()).insert(
        scopes.to_string(),
        (
            token.clone(),
            std::time::Instant::now() + std::time::Duration::from_secs(ttl),
        ),
    );
    Ok(token)
}

fn gcloud_adc_path() -> Option<String> {
    let dir = std::env::var("CLOUDSDK_CONFIG")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".config/gcloud"))
        })?;
    let path = dir.join("application_default_credentials.json");
    path.is_file().then(|| path.to_string_lossy().into_owned())
}

pub(crate) fn access_token(scopes: &str) -> Result<String, String> {
    if let Ok(t) =
        std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN").or_else(|_| std::env::var("ACCESS_TOKEN"))
        && !t.is_empty()
    {
        return Ok(t);
    }
    if let Ok(path) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
        && !path.is_empty()
    {
        return service_account_token(&path, scopes);
    }
    if let Some(path) = gcloud_adc_path()
        && let Ok(token) = authorized_user_token(&path, scopes)
    {
        return Ok(token);
    }
    let url = format!(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token?scopes={scopes}"
    );
    let res = http()
        .get(&url)
        .header("Metadata-Flavor", "Google")
        .call()
        .map_err(|e| format!("ADC metadata server unavailable: {e}"))?;
    if res.status().as_u16() != 200 {
        return Err(format!(
            "ADC metadata server returned HTTP {}",
            res.status().as_u16()
        ));
    }
    let reply: serde_json::Value = res
        .into_body()
        .read_json()
        .map_err(|e| format!("unreadable metadata reply: {e}"))?;
    reply["access_token"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| "metadata reply has no access_token".into())
}

fn bearer(args: &[Value], i: usize) -> Result<String, crate::RuntimeError> {
    match args.get(i) {
        Some(Value::Str(t)) if !t.is_empty() => Ok(t.to_string()),
        Some(Value::Enum(e)) if e.variant == "None" => {
            access_token("https://www.googleapis.com/auth/cloud-platform").map_err(err)
        }
        None => access_token("https://www.googleapis.com/auth/cloud-platform").map_err(err),
        Some(_) => Err(err("std.gcp: token must be Text or None")),
    }
}

/// Base URLs overridáveis para emuladores/mock local (STORTAGE_EMULATOR_HOST,
/// BIGQUERY_API_ENDPOINT, etc.) e para validação sem credenciais reais.
fn endpoint(env_var: &str, default: &str) -> String {
    std::env::var(env_var)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| v.trim_end_matches('/').to_string())
        .unwrap_or_else(|| default.to_string())
}

pub(crate) fn call(name: &str, args: &[Value]) -> Result<Value, crate::RuntimeError> {
    let f = name.strip_prefix("std::gcp::").unwrap_or(name);
    match f {
        "access_token" => {
            if !(1..=2).contains(&args.len()) {
                return Err(err(
                    "std.gcp.access_token takes scopes and an optional credential path",
                ));
            }
            let scopes = scopes_of(&args[0])?;
            let token = match args.get(1) {
                Some(Value::Str(path)) => service_account_token(path, &scopes).map_err(err)?,
                None => access_token(&scopes).map_err(err)?,
                Some(_) => return Err(err("std.gcp.access_token: path must be Text")),
            };
            ok(Value::str(token))
        }
        "gcs_read" => {
            if !(2..=3).contains(&args.len()) {
                return Err(err(
                    "std.gcp.gcs_read takes bucket, object and an optional token",
                ));
            }
            let (bucket, object) = (want_str(&args[0])?, want_str(&args[1])?);
            let token = bearer(args, 2)?;
            let url = format!(
                "{}/storage/v1/b/{bucket}/o/{}?alt=media",
                endpoint("TELVAX_GCS_ENDPOINT", "https://storage.googleapis.com"),
                percent_encode(&object)
            );
            let res = http()
                .get(&url)
                .header("Authorization", format!("Bearer {token}"))
                .call()
                .map_err(|e| err(format!("GCS read failed: {e}")))?;
            let status = res.status().as_u16();
            let mut body = Vec::new();
            std::io::Read::read_to_end(&mut res.into_body().as_reader(), &mut body)
                .map_err(|e| err(format!("GCS read body failed: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!("GCS GET returned HTTP {status}"));
            }
            ok(Value::Native(crate::value::Native::Bytes(
                std::sync::Arc::new(body),
            )))
        }
        "gcs_write" => {
            if !(3..=4).contains(&args.len()) {
                return Err(err(
                    "std.gcp.gcs_write takes bucket, object, data and an optional token",
                ));
            }
            let (bucket, object) = (want_str(&args[0])?, want_str(&args[1])?);
            let bytes = match &args[2] {
                Value::Native(crate::value::Native::Bytes(b)) => b.to_vec(),
                Value::Str(s) => s.as_bytes().to_vec(),
                other => {
                    return Err(err(format!(
                        "std.gcp.gcs_write: data must be Text or Bytes, found {}",
                        other.type_name()
                    )));
                }
            };
            let token = bearer(args, 3)?;
            let url = format!(
                "{}/upload/storage/v1/b/{bucket}/o?uploadType=media&name={}",
                endpoint("TELVAX_GCS_ENDPOINT", "https://storage.googleapis.com"),
                percent_encode(&object)
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .header("Content-Type", "application/octet-stream")
                .send(&bytes)
                .map_err(|e| err(format!("GCS write failed: {e}")))?;
            let status = res.status().as_u16();
            if !(200..300).contains(&status) {
                return fail(format!("GCS upload returned HTTP {status}"));
            }
            ok(Value::Unit)
        }
        "bigquery_query" => {
            if !(2..=3).contains(&args.len()) {
                return Err(err(
                    "std.gcp.bigquery_query takes project, query and an optional token",
                ));
            }
            let (project, query) = (want_str(&args[0])?, want_str(&args[1])?);
            let token = bearer(args, 2)?;
            let url = format!(
                "{}/bigquery/v2/projects/{project}/queries",
                endpoint("TELVAX_BQ_ENDPOINT", "https://bigquery.googleapis.com")
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(serde_json::json!({ "query": query, "useLegacySql": false }))
                .map_err(|e| err(format!("BigQuery query failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable BigQuery reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!(
                    "BigQuery returned HTTP {status}: {}",
                    reply["error"]["message"]
                ));
            }
            ok(Value::str(reply.to_string()))
        }
        "bigquery_load" => {
            if !(3..=4).contains(&args.len()) {
                return Err(err(
                    "std.gcp.bigquery_load takes project, dataset, table, source_uri and an optional token",
                ));
            }
            let project = want_str(&args[0])?;
            let dataset = want_str(&args[1])?;
            let table = want_str(&args[2])?;
            let source = want_str(&args[3])?;
            let token = bearer(args, 4)?;
            let format = if source.to_ascii_lowercase().ends_with(".parquet") {
                "PARQUET"
            } else {
                "CSV"
            };
            let url = format!(
                "{}/bigquery/v2/projects/{project}/jobs",
                endpoint("TELVAX_BQ_ENDPOINT", "https://bigquery.googleapis.com")
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(serde_json::json!({
                    "configuration": {
                        "load": {
                            "sourceUris": [source],
                            "destinationTable": { "projectId": project, "datasetId": dataset, "tableId": table },
                            "sourceFormat": format,
                            "writeDisposition": "WRITE_TRUNCATE",
                            "createDisposition": "CREATE_NEVER",
                        }
                    }
                }))
                .map_err(|e| err(format!("BigQuery load failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable BigQuery load reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!(
                    "BigQuery load returned HTTP {status}: {}",
                    reply["error"]["message"]
                ));
            }
            ok(Value::str(reply.to_string()))
        }
        "gcs_list" => {
            if !(1..=3).contains(&args.len()) {
                return Err(err(
                    "std.gcp.gcs_list takes bucket, optional prefix and optional token",
                ));
            }
            let bucket = want_str(&args[0])?;
            let prefix = match args.get(1) {
                Some(Value::Str(p)) => Some(p.to_string()),
                None => None,
                Some(Value::Enum(e)) if e.variant == "None" => None,
                Some(_) => return Err(err("std.gcp.gcs_list: prefix must be Text or None")),
            };
            let token = bearer(args, if args.len() >= 3 { 2 } else { 1 })?;
            let mut url = format!(
                "{}/storage/v1/b/{bucket}/o",
                endpoint("TELVAX_GCS_ENDPOINT", "https://storage.googleapis.com")
            );
            if let Some(p) = prefix {
                url.push_str(&format!("?prefix={}", percent_encode(&p)));
            }
            let res = http()
                .get(&url)
                .header("Authorization", format!("Bearer {token}"))
                .call()
                .map_err(|e| err(format!("GCS list failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable GCS list reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!("GCS list returned HTTP {status}"));
            }
            ok(Value::str(reply.to_string()))
        }
        "gcs_copy" => {
            if !(4..=5).contains(&args.len()) {
                return Err(err(
                    "std.gcp.gcs_copy takes src_bucket, src_object, dst_bucket, dst_object and an optional token",
                ));
            }
            let (sb, so, db, do_) = (
                want_str(&args[0])?,
                want_str(&args[1])?,
                want_str(&args[2])?,
                want_str(&args[3])?,
            );
            let token = bearer(args, 4)?;
            let url = format!(
                "{}/storage/v1/b/{sb}/o/{}/copyTo/b/{db}/o/{}",
                endpoint("TELVAX_GCS_ENDPOINT", "https://storage.googleapis.com"),
                percent_encode(&so),
                percent_encode(&do_)
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send(&[])
                .map_err(|e| err(format!("GCS copy failed: {e}")))?;
            let status = res.status().as_u16();
            if !(200..300).contains(&status) {
                return fail(format!("GCS copy returned HTTP {status}"));
            }
            ok(Value::Unit)
        }
        "gcs_delete" => {
            if !(2..=3).contains(&args.len()) {
                return Err(err(
                    "std.gcp.gcs_delete takes bucket, object and an optional token",
                ));
            }
            let (bucket, object) = (want_str(&args[0])?, want_str(&args[1])?);
            let token = bearer(args, 2)?;
            let url = format!(
                "{}/storage/v1/b/{bucket}/o/{}",
                endpoint("TELVAX_GCS_ENDPOINT", "https://storage.googleapis.com"),
                percent_encode(&object)
            );
            let res = http()
                .delete(&url)
                .header("Authorization", format!("Bearer {token}"))
                .call()
                .map_err(|e| err(format!("GCS delete failed: {e}")))?;
            let status = res.status().as_u16();
            if !(200..300).contains(&status) {
                return fail(format!("GCS delete returned HTTP {status}"));
            }
            ok(Value::Unit)
        }
        "secret_access" => {
            if !(2..=4).contains(&args.len()) {
                return Err(err(
                    "std.gcp.secret_access takes project, secret, optional version and optional token",
                ));
            }
            let (project, secret) = (want_str(&args[0])?, want_str(&args[1])?);
            let version = match args.get(2) {
                Some(Value::Str(v)) => v.to_string(),
                Some(Value::Int(i)) => i.to_string(),
                None => "latest".to_string(),
                Some(Value::Enum(e)) if e.variant == "None" => "latest".to_string(),
                Some(_) => {
                    return Err(err(
                        "std.gcp.secret_access: version must be Text, Int or None",
                    ));
                }
            };
            let token = bearer(args, 3)?;
            let url = format!(
                "{}/secretmanager/v1/projects/{project}/secrets/{secret}/versions/{version}:access",
                endpoint("TELVAX_SM_ENDPOINT", "https://secretmanager.googleapis.com")
            );
            let res = http()
                .get(&url)
                .header("Authorization", format!("Bearer {token}"))
                .call()
                .map_err(|e| err(format!("Secret Manager access failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable Secret Manager reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!("Secret Manager returned HTTP {status}"));
            }
            let payload = reply["payload"]["data"].as_str().unwrap_or("").to_string();
            use base64::Engine;
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(&payload)
                .map_err(|e| err(format!("invalid secret payload: {e}")))?;
            ok(Value::str(String::from_utf8_lossy(&decoded)))
        }
        "pubsub_publish" => {
            if !(3..=4).contains(&args.len()) {
                return Err(err(
                    "std.gcp.pubsub_publish takes project, topic, data and an optional token",
                ));
            }
            let (project, topic, data) = (
                want_str(&args[0])?,
                want_str(&args[1])?,
                want_str(&args[2])?,
            );
            let token = bearer(args, 3)?;
            let url = format!(
                "{}/v1/projects/{project}/topics/{topic}:publish",
                endpoint("TELVAX_PUBSUB_ENDPOINT", "https://pubsub.googleapis.com")
            );
            use base64::Engine;
            let encoded = base64::engine::general_purpose::STANDARD.encode(data.as_bytes());
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(serde_json::json!({ "messages": [{ "data": encoded }] }))
                .map_err(|e| err(format!("Pub/Sub publish failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable Pub/Sub reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!("Pub/Sub returned HTTP {status}"));
            }
            ok(Value::str(reply.to_string()))
        }
        "vertex_generate" => {
            if !(4..=5).contains(&args.len()) {
                return Err(err(
                    "std.gcp.vertex_generate takes project, location, model, prompt and an optional token",
                ));
            }
            let (project, location, model, prompt) = (
                want_str(&args[0])?,
                want_str(&args[1])?,
                want_str(&args[2])?,
                want_str(&args[3])?,
            );
            let token = bearer(args, 4)?;
            let default = format!("https://{location}-aiplatform.googleapis.com");
            let url = format!(
                "{}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent",
                endpoint("TELVAX_VERTEX_ENDPOINT", &default)
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(serde_json::json!({
                    "contents": [{ "role": "user", "parts": [{ "text": prompt }] }]
                }))
                .map_err(|e| err(format!("Vertex generateContent failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable Vertex reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!(
                    "Vertex generateContent returned HTTP {status}: {}",
                    reply["error"]["message"]
                ));
            }
            let text = reply["candidates"][0]["content"]["parts"][0]["text"]
                .as_str()
                .unwrap_or("")
                .to_string();
            ok(Value::str(text))
        }
        "pubsub_pull" => {
            if !(3..=4).contains(&args.len()) {
                return Err(err(
                    "std.gcp.pubsub_pull takes project, subscription, max_messages and an optional wait_seconds",
                ));
            }
            let project = want_str(&args[0])?;
            let subscription = want_str(&args[1])?;
            let max = want_usize(&args[2])?;
            let wait = args.get(3).map(want_usize).transpose()?.unwrap_or(0);
            let token = access_token("https://www.googleapis.com/auth/pubsub").map_err(err)?;
            let url = format!(
                "{}/v1/projects/{project}/subscriptions/{subscription}:pull",
                endpoint("TELVAX_PUBSUB_ENDPOINT", "https://pubsub.googleapis.com")
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(
                    serde_json::json!({ "maxMessages": max, "returnImmediately": wait == 0 }),
                )
                .map_err(|e| err(format!("Pub/Sub pull failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable Pub/Sub pull reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!(
                    "Pub/Sub pull returned HTTP {status}: {}",
                    reply["error"]["message"]
                ));
            }
            use base64::Engine;
            let mut out = Vec::new();
            for m in reply["receivedMessages"].as_array().into_iter().flatten() {
                let ack = m["ackId"].as_str().unwrap_or("").to_string();
                let encoded = m["message"]["data"].as_str().unwrap_or("");
                let data = base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|e| err(format!("invalid Pub/Sub message data: {e}")))?;
                let text = String::from_utf8_lossy(&data).into_owned();
                out.push(Value::Native(crate::value::Native::Json(
                    std::sync::Arc::new(serde_json::json!({ "ackId": ack, "data": text })),
                )));
            }
            ok(Value::vec(out))
        }
        "pubsub_ack" => {
            if args.len() != 3 {
                return Err(err(
                    "std.gcp.pubsub_ack takes project, subscription and ack_ids",
                ));
            }
            let project = want_str(&args[0])?;
            let subscription = want_str(&args[1])?;
            let ids: Vec<String> = match &args[2] {
                Value::Vec(v) => v
                    .snapshot()
                    .iter()
                    .map(want_str)
                    .collect::<Result<_, _>>()?,
                other => {
                    return Err(err(format!(
                        "ack_ids must be List[Text], found {}",
                        other.type_name()
                    )));
                }
            };
            if ids.is_empty() {
                return ok(Value::Unit);
            }
            let token = access_token("https://www.googleapis.com/auth/pubsub").map_err(err)?;
            let url = format!(
                "{}/v1/projects/{project}/subscriptions/{subscription}:acknowledge",
                endpoint("TELVAX_PUBSUB_ENDPOINT", "https://pubsub.googleapis.com")
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(serde_json::json!({ "ackIds": ids }))
                .map_err(|e| err(format!("Pub/Sub ack failed: {e}")))?;
            let status = res.status().as_u16();
            if !(200..300).contains(&status) {
                return fail(format!("Pub/Sub ack returned HTTP {status}"));
            }
            ok(Value::Unit)
        }
        "bigquery_insert_rows" => {
            if args.len() != 4 {
                return Err(err(
                    "std.gcp.bigquery_insert_rows takes project, dataset, table and rows",
                ));
            }
            let (project, dataset, table) = (
                want_str(&args[0])?,
                want_str(&args[1])?,
                want_str(&args[2])?,
            );
            let rows: Vec<serde_json::Value> = match &args[3] {
                Value::Vec(v) => v.snapshot().iter().map(|r| r.to_json()).collect(),
                other => {
                    return Err(err(format!(
                        "rows must be List[Value], found {}",
                        other.type_name()
                    )));
                }
            };
            if rows.is_empty() {
                return ok(Value::Unit);
            }
            let token = bearer(args, 4)?;
            let url = format!(
                "{}/bigquery/v2/projects/{project}/datasets/{dataset}/tables/{table}/insertAll",
                endpoint("TELVAX_BQ_ENDPOINT", "https://bigquery.googleapis.com")
            );
            let payload = serde_json::json!({
                "rows": rows.into_iter().map(|row| serde_json::json!({ "json": row })).collect::<Vec<_>>()
            });
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(payload)
                .map_err(|e| err(format!("BigQuery insertAll failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable BigQuery insertAll reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!(
                    "BigQuery insertAll returned HTTP {status}: {}",
                    reply["error"]["message"]
                ));
            }
            if reply["insertErrors"]
                .as_array()
                .is_some_and(|e| !e.is_empty())
            {
                return fail(format!("BigQuery insertAll insertErrors: {reply}"));
            }
            ok(Value::Unit)
        }
        "bigquery_query_rows" => {
            if !(2..=3).contains(&args.len()) {
                return Err(err(
                    "std.gcp.bigquery_query_rows takes project, query and an optional token",
                ));
            }
            let (project, query) = (want_str(&args[0])?, want_str(&args[1])?);
            let token = bearer(args, 2)?;
            let url = format!(
                "{}/bigquery/v2/projects/{project}/queries",
                endpoint("TELVAX_BQ_ENDPOINT", "https://bigquery.googleapis.com")
            );
            let res = http()
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .send_json(serde_json::json!({ "query": query, "useLegacySql": false }))
                .map_err(|e| err(format!("BigQuery query failed: {e}")))?;
            let status = res.status().as_u16();
            let reply: serde_json::Value = res
                .into_body()
                .read_json()
                .map_err(|e| err(format!("unreadable BigQuery reply: {e}")))?;
            if !(200..300).contains(&status) {
                return fail(format!(
                    "BigQuery returned HTTP {status}: {}",
                    reply["error"]["message"]
                ));
            }
            let names: Vec<&str> = reply["schema"]["fields"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|f| f["name"].as_str())
                .collect();
            let mut rows = Vec::new();
            for row in reply["rows"].as_array().into_iter().flatten() {
                let mut obj = serde_json::Map::new();
                for (i, cell) in row["f"].as_array().into_iter().flatten().enumerate() {
                    if let Some(name) = names.get(i) {
                        obj.insert(
                            (*name).to_string(),
                            cell.get("v").cloned().unwrap_or(serde_json::Value::Null),
                        );
                    }
                }
                rows.push(Value::Native(crate::value::Native::Json(
                    std::sync::Arc::new(serde_json::Value::Object(obj)),
                )));
            }
            ok(Value::vec(rows))
        }
        "gcs_write_batch" => {
            if !(2..=3).contains(&args.len()) {
                return Err(err(
                    "std.gcp.gcs_write_batch takes bucket, objects and an optional token",
                ));
            }
            let bucket = want_str(&args[0])?;
            let objects: Vec<Value> = match &args[1] {
                Value::Vec(v) => v.snapshot().to_vec(),
                other => {
                    return Err(err(format!(
                        "objects must be List[Value], found {}",
                        other.type_name()
                    )));
                }
            };
            let token = bearer(args, 2)?;
            let base = endpoint("TELVAX_GCS_ENDPOINT", "https://storage.googleapis.com");
            let concurrency = std::env::var("TELVAX_HTTP_CONCURRENCY")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(16)
                .clamp(1, 64);
            let results: Vec<Value> = std::thread::scope(|scope| {
                use std::sync::{Arc, Mutex};
                let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let out = Arc::new(Mutex::new(vec![Value::Unit; objects.len()]));
                let objs = &objects;
                let (bucket, token, base) = (&bucket, &token, &base);
                for _ in 0..concurrency.min(objs.len()) {
                    let next = next.clone();
                    let out = out.clone();
                    scope.spawn(move || {
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(obj) = objs.get(i) else { break };
                            let j = obj.to_json();
                            let name = j["name"].as_str().unwrap_or("").to_string();
                            let data = j["data"].as_str().unwrap_or("").to_string();
                            let url = format!(
                                "{base}/upload/storage/v1/b/{bucket}/o?uploadType=media&name={}",
                                percent_encode(&name)
                            );
                            let res = http()
                                .post(&url)
                                .header("Authorization", format!("Bearer {token}"))
                                .header("Content-Type", "application/octet-stream")
                                .send(data.as_bytes());
                            let v = match res {
                                Ok(r) if (200..300).contains(&r.status().as_u16()) => {
                                    Value::Str(std::sync::Arc::from(name))
                                }
                                Ok(r) => Value::Err(Box::new(Value::str(format!(
                                    "GCS upload {name} returned HTTP {}",
                                    r.status().as_u16()
                                )))),
                                Err(e) => Value::Err(Box::new(Value::str(format!(
                                    "GCS upload {name} failed: {e}"
                                )))),
                            };
                            out.lock().unwrap_or_else(|e| e.into_inner())[i] = v;
                        }
                    });
                }
                match Arc::try_unwrap(out) {
                    Ok(m) => m.into_inner().unwrap_or_else(|e| e.into_inner()),
                    Err(a) => a.lock().unwrap_or_else(|e| e.into_inner()).clone(),
                }
            });
            ok(Value::vec(results))
        }
        _ => Err(err(format!("std.gcp has no function `{f}`"))),
    }
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}
