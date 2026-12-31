//! `std.infra`: typed infrastructure declared in Telvax and lowered directly to GCP REST APIs
//! with ADC (#710), without Terraform CLI, provider downloads or HCL evaluation.
//!
//! The spec is a JSON object (a Telvax `type` converts to JSON with `to_json()`):
//! ```text
//! {"project": "p", "location": "us-central1", "resources": [
//!   {"kind": "gcs_bucket", "name": "b"},
//!   {"kind": "bq_dataset", "name": "d"},
//!   {"kind": "cloud_run_job", "name": "j", "image": "gcr.io/p/app:1", "cpu": "2", "memory": "2Gi"}
//! ]}
//! ```

use std::collections::BTreeMap;

use serde_json::{Value as J, json};

use crate::RuntimeError;
use crate::value::Value;

fn err(msg: impl Into<String>) -> Result<Value, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn ok(v: J) -> Result<Value, RuntimeError> {
    Ok(Value::str(v.to_string()))
}

fn fail(msg: impl Into<String>) -> Result<Value, RuntimeError> {
    Ok(Value::Err(Box::new(Value::str(msg))))
}

fn endpoint() -> String {
    std::env::var("TELVAX_INFRA_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| v.trim_end_matches('/').to_string())
        .unwrap_or_default()
}

fn token() -> Result<String, RuntimeError> {
    crate::gcp::access_token(vec![
        "https://www.googleapis.com/auth/cloud-platform".into(),
    ])
    .map_err(RuntimeError::new)
}

fn base(kind: &str, spec: &J) -> String {
    let project = spec["project"].as_str().unwrap_or("");
    let location = spec["location"].as_str().unwrap_or("us-central1");
    let prefix = endpoint();
    if !prefix.is_empty() {
        return prefix.clone();
    }
    match kind {
        "gcs_bucket" => "https://storage.googleapis.com".into(),
        "bq_dataset" | "bq_table" => "https://bigquery.googleapis.com".into(),
        "cloud_run_job" => format!("https://{location}-run.googleapis.com"),
        "scheduler_job" => "https://cloudscheduler.googleapis.com".into(),
        _ => String::new(),
    }
    .trim_end_matches('/')
    .to_string()
    .replace("PROJECT", project)
    .replace("LOCATION", location)
}

/// REST path and body for one resource. `body` is the desired payload for create/update.
fn resource(kind: &str, r: &J, spec: &J) -> Result<(String, String, J), String> {
    let project = spec["project"].as_str().unwrap_or("");
    let location = spec["location"].as_str().unwrap_or("us-central1");
    let name = r["name"].as_str().ok_or("resource needs a `name`")?;
    let (path, body) = match kind {
        "gcs_bucket" => (
            format!("/storage/v1/b/{name}"),
            json!({ "name": name, "location": r["location"].as_str().unwrap_or("US") }),
        ),
        "bq_dataset" => (
            format!("/bigquery/v2/projects/{project}/datasets/{name}"),
            json!({ "datasetReference": { "projectId": project, "datasetId": name },
                    "location": r["location"].as_str().unwrap_or(location) }),
        ),
        "bq_table" => {
            let dataset = r["dataset"].as_str().ok_or("bq_table needs a `dataset`")?;
            (
                format!("/bigquery/v2/projects/{project}/datasets/{dataset}/tables/{name}"),
                json!({ "tableReference": { "projectId": project, "datasetId": dataset, "tableId": name },
                        "schema": r.get("schema").cloned().unwrap_or(json!({ "fields": [] })) }),
            )
        }
        "cloud_run_job" => {
            let mut template = json!({
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [{
                                "image": r["image"].as_str().unwrap_or(""),
                                "resources": {
                                    "limits": {
                                        "cpu": r["cpu"].as_str().unwrap_or("1"),
                                        "memory": r["memory"].as_str().unwrap_or("512Mi")
                                    }
                                }
                            }]
                        }
                    }
                }
            });
            if let Some(env) = r.get("env") {
                template["spec"]["template"]["spec"]["containers"][0]["env"] = env.clone();
            }
            (
                format!("/apis/run.googleapis.com/v1/namespaces/{project}/jobs/{name}"),
                template,
            )
        }
        "scheduler_job" => {
            let schedule = r["schedule"]
                .as_str()
                .ok_or("scheduler_job needs a `schedule`")?;
            let job = r["job"].as_str().ok_or("scheduler_job needs a `job`")?;
            let uri = format!(
                "https://{location}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/{project}/jobs/{job}:run"
            );
            (
                format!("/v1/projects/{project}/locations/{location}/jobs/{name}"),
                json!({ "schedule": schedule, "httpTarget": { "uri": uri, "httpMethod": "POST",
                         "oidcToken": { "serviceAccountEmail": r["service_account"].as_str().unwrap_or("") } } }),
            )
        }
        other => return Err(format!("std.infra: unknown resource kind `{other}`")),
    };
    Ok((path, body))
}

fn get(kind: &str, r: &J, spec: &J, tok: &str) -> Result<Option<J>, RuntimeError> {
    let (path, _) = resource(kind, r, spec).map_err(RuntimeError::new)?;
    let url = format!("{}{path}", base(kind, spec));
    let res = crate::services::shared_http_agent()
        .get(&url)
        .header("Authorization", format!("Bearer {tok}"))
        .call()
        .map_err(|e| RuntimeError::new(format!("std.infra GET {url} failed: {e}")))?;
    let status = res.status().as_u16();
    if status == 404 {
        return Ok(None);
    }
    let body: J = res
        .into_body()
        .read_json()
        .map_err(|e| RuntimeError::new(format!("std.infra: invalid GET reply: {e}")))?;
    if !(200..300).contains(&status) {
        return Err(RuntimeError::new(format!(
            "std.infra GET {url} returned HTTP {status}: {}",
            body["error"]["message"].as_str().unwrap_or("")
        )));
    }
    Ok(Some(body))
}

fn write(kind: &str, r: &J, spec: &J, tok: &str, method: &str) -> Result<(), RuntimeError> {
    let (path, body) = resource(kind, r, spec).map_err(RuntimeError::new)?;
    let url = if method == "POST" && kind == "gcs_bucket" {
        format!("{}/storage/v1/b", base(kind, spec))
    } else {
        format!("{}{path}", base(kind, spec))
    };
    let res = crate::services::shared_http_agent()
        .request(method.to_uppercase().as_str(), &url)
        .header("Authorization", format!("Bearer {tok}"))
        .header("Content-Type", "application/json")
        .send_json(body)
        .map_err(|e| RuntimeError::new(format!("std.infra {method} {url} failed: {e}")))?;
    let status = res.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(RuntimeError::new(format!(
            "std.infra {method} {url} returned HTTP {status}"
        )));
    }
    Ok(())
}

fn delete(kind: &str, r: &J, spec: &J, tok: &str) -> Result<bool, RuntimeError> {
    let (path, _) = resource(kind, r, spec).map_err(RuntimeError::new)?;
    let url = format!("{}{path}", base(kind, spec));
    let res = crate::services::shared_http_agent()
        .delete(&url)
        .header("Authorization", format!("Bearer {tok}"))
        .call()
        .map_err(|e| RuntimeError::new(format!("std.infra DELETE {url} failed: {e}")))?;
    Ok((200..300).contains(&res.status().as_u16()) || res.status().as_u16() == 404)
}

fn parse(args: &[Value]) -> Result<J, RuntimeError> {
    if args.len() != 1 {
        return err("std.infra: expected a spec as JSON Text");
    }
    let Value::Str(s) = &args[0] else {
        return err("std.infra: spec must be JSON Text");
    };
    serde_json::from_str(s).map_err(|e| RuntimeError::new(format!("std.infra: invalid spec: {e}")))
}

fn desired_fields(kind: &str, r: &J, spec: &J) -> Result<J, RuntimeError> {
    let (_, body) = resource(kind, r, spec).map_err(RuntimeError::new)?;
    Ok(body)
}

/// Compares desired fields with the current API state, ignoring keys the API adds itself.
fn diff(current: &J, desired: &J) -> bool {
    match (current, desired) {
        (J::Object(cur), J::Object(des)) => des.iter().any(|(k, v)| match cur.get(k) {
            None => true,
            Some(cv) => diff(cv, v),
        }),
        (J::Array(cur), J::Array(des)) => {
            cur.len() != des.len() || cur.iter().zip(des).any(|(a, b)| diff(a, b))
        }
        (a, b) => a != b,
    }
}

fn plan(args: &[Value]) -> Result<Value, RuntimeError> {
    let spec = parse(args)?;
    let tok = token()?;
    let mut out = json!({ "add": [], "change": [], "unchanged": [] });
    for r in spec["resources"].as_array().into_iter().flatten() {
        let kind = r["kind"].as_str().unwrap_or("");
        let name = r["name"].as_str().unwrap_or("");
        let desired = desired_fields(kind, r, &spec)?;
        match get(kind, r, &spec, &tok)? {
            None => out["add"]
                .as_array_mut()
                .unwrap()
                .push(json!({ "kind": kind, "name": name })),
            Some(cur) if diff(&cur, &desired) => out["change"]
                .as_array_mut()
                .unwrap()
                .push(json!({ "kind": kind, "name": name })),
            Some(_) => out["unchanged"]
                .as_array_mut()
                .unwrap()
                .push(json!({ "kind": kind, "name": name })),
        }
    }
    ok(out)
}

fn apply(args: &[Value]) -> Result<Value, RuntimeError> {
    let spec = parse(args)?;
    let tok = token()?;
    let mut applied = Vec::new();
    let mut unchanged = Vec::new();
    for r in spec["resources"].as_array().into_iter().flatten() {
        let kind = r["kind"].as_str().unwrap_or("");
        let name = r["name"].as_str().unwrap_or("");
        let desired = desired_fields(kind, r, &spec)?;
        match get(kind, r, &spec, &tok)? {
            None => {
                write(kind, r, &spec, &tok, "POST")?;
                applied.push(json!({ "kind": kind, "name": name, "action": "create" }));
            }
            Some(cur) if diff(&cur, &desired) => {
                let method = if kind == "gcs_bucket" { "PATCH" } else { "PUT" };
                write(kind, r, &spec, &tok, method)?;
                applied.push(json!({ "kind": kind, "name": name, "action": "update" }));
            }
            Some(_) => unchanged.push(json!({ "kind": kind, "name": name })),
        }
    }
    ok(json!({ "applied": applied, "unchanged": unchanged }))
}

fn destroy(args: &[Value]) -> Result<Value, RuntimeError> {
    let spec = parse(args)?;
    let tok = token()?;
    let mut removed = Vec::new();
    for r in spec["resources"].as_array().into_iter().flatten() {
        let kind = r["kind"].as_str().unwrap_or("");
        let name = r["name"].as_str().unwrap_or("");
        if delete(kind, r, &spec, &tok)? {
            removed.push(json!({ "kind": kind, "name": name }));
        }
    }
    ok(json!({ "removed": removed }))
}

fn state(args: &[Value]) -> Result<Value, RuntimeError> {
    let spec = parse(args)?;
    let tok = token()?;
    let mut found = BTreeMap::new();
    for r in spec["resources"].as_array().into_iter().flatten() {
        let kind = r["kind"].as_str().unwrap_or("");
        let name = r["name"].as_str().unwrap_or("");
        if let Some(cur) = get(kind, r, &spec, &tok)? {
            found.insert(format!("{kind}/{name}"), cur);
        }
    }
    ok(json!({ "resources": found }))
}

pub(crate) fn call(name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    match name.rsplit("::").next().unwrap_or(name) {
        "plan" => plan(args),
        "apply" => apply(args),
        "destroy" => destroy(args),
        "state" => state(args),
        other => fail(format!("std.infra has no function `{other}`")),
    }
}

#[cfg(test)]
mod infra_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn mock() -> (
        String,
        Arc<Mutex<BTreeMap<String, J>>>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let store = Arc::new(Mutex::new(BTreeMap::<String, J>::new()));
        let s = store.clone();
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let mut lines = req.lines();
                let first = lines.next().unwrap_or("");
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap_or("GET");
                let path = parts.next().unwrap_or("/");
                let mut body = String::new();
                for line in lines {
                    if line.trim().is_empty() {
                        let mut content = [0u8; 8192];
                        let m = stream.read(&mut content).unwrap_or(0);
                        body = String::from_utf8_lossy(&content[..m]).to_string();
                        break;
                    }
                }
                let mut map = s.lock().unwrap();
                let (status, reply) = match method {
                    "GET" => match map.get(path) {
                        Some(v) => ("200 OK", v.clone()),
                        None => ("404 Not Found", json!({"error": {"message": "missing"}})),
                    },
                    "DELETE" => {
                        map.remove(path);
                        ("204 No Content", json!({}))
                    }
                    _ => {
                        let v: J = serde_json::from_str(&body).unwrap_or(json!({}));
                        map.insert(path.to_string(), v.clone());
                        ("200 OK", v)
                    }
                };
                let payload = reply.to_string();
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        (format!("http://{addr}"), store, handle)
    }

    #[test]
    fn plan_apply_state_and_destroy_round_trip() {
        let (url, store, handle) = mock();
        std::env::set_var("TELVAX_INFRA_ENDPOINT", &url);
        std::env::set_var("TELVAX_GCP_ACCESS_TOKEN", "test-token");
        let spec = json!({
            "project": "p", "location": "us-central1",
            "resources": [
                {"kind": "gcs_bucket", "name": "data"},
                {"kind": "cloud_run_job", "name": "etl", "image": "gcr.io/p/etl:1", "cpu": "2", "memory": "2Gi"}
            ]
        })
        .to_string();
        let args = [Value::str(&spec)];
        let p = plan(&args).unwrap();
        let Value::Str(p) = p else {
            panic!("expected Text")
        };
        assert_eq!(
            serde_json::from_str::<J>(&p).unwrap()["add"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            apply(&args)
                .unwrap()
                .to_string()
                .contains("\"action\":\"create\""),
            true
        );
        let Value::Str(p2) = plan(&args).unwrap() else {
            panic!("expected Text")
        };
        assert_eq!(
            serde_json::from_str::<J>(&p2).unwrap()["unchanged"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert!(
            state(&args)
                .unwrap()
                .to_string()
                .contains("gcs_bucket/data")
        );
        assert_eq!(store.lock().unwrap().len(), 2);
        assert!(destroy(&args).unwrap().to_string().contains("\"removed\""));
        assert_eq!(store.lock().unwrap().len(), 0);
        std::env::remove_var("TELVAX_INFRA_ENDPOINT");
        std::env::remove_var("TELVAX_GCP_ACCESS_TOKEN");
        handle.join().unwrap();
    }
}
