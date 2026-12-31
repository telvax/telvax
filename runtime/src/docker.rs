//! `std.docker`: cliente nativo do Docker Engine API (Unix socket ou TCP), sem CLI nem `docker-py`.
//! Fala HTTP/1.1 direto com o daemon (`TELVAX_DOCKER_HOST`, padrão `unix:///var/run/docker.sock`
//! ou `~/.docker/run/docker.sock`), permitindo orquestrar containers em `.tvx` com `Result/?`,
//! `std.task` e sem importar SDK Python (#710).

use std::io::{BufRead, Read, Write};
use std::net::TcpStream;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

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

fn want_str(v: &Value) -> Result<String, crate::RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => Err(err(format!("expected Text, found {}", other.type_name()))),
    }
}

enum Transport {
    #[cfg(unix)]
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Write for Transport {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
            Self::Tcp(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
            Self::Tcp(s) => s.flush(),
        }
    }
}

impl Read for Transport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
            Self::Tcp(s) => s.read(buf),
        }
    }
}

fn host() -> String {
    std::env::var("TELVAX_DOCKER_HOST").unwrap_or_else(|_| {
        let candidates = ["/var/run/docker.sock", "~/.docker/run/docker.sock"];
        for c in candidates {
            let p = if let Some(rest) = c.strip_prefix("~/") {
                std::env::var("HOME").unwrap_or_default() + "/" + rest
            } else {
                c.to_string()
            };
            if std::path::Path::new(&p).exists() {
                return format!("unix://{p}");
            }
        }
        "unix:///var/run/docker.sock".to_string()
    })
}

fn connect() -> Result<Transport, String> {
    let h = host();
    if let Some(path) = h.strip_prefix("unix://") {
        #[cfg(unix)]
        {
            UnixStream::connect(path)
                .map(Transport::Unix)
                .map_err(|e| format!("cannot connect to Docker socket `{path}`: {e}"))
        }
        #[cfg(not(unix))]
        {
            Err(format!(
                "Unix Docker sockets are unavailable on this platform: `{path}`"
            ))
        }
    } else if let Some(addr) = h
        .strip_prefix("tcp://")
        .or_else(|| h.strip_prefix("http://"))
    {
        TcpStream::connect(addr)
            .map(Transport::Tcp)
            .map_err(|e| format!("cannot connect to Docker `{addr}`: {e}"))
    } else {
        Err(format!("unsupported TELVAX_DOCKER_HOST `{h}`"))
    }
}

/// HTTP/1.1 over the Engine socket; returns `(status, body)`.
fn request(method: &str, path: &str, body: Option<&[u8]>) -> Result<(u16, String), String> {
    let mut conn = connect()?;
    let body = body.unwrap_or(&[]);
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: docker\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    conn.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    conn.write_all(body).map_err(|e| e.to_string())?;
    conn.flush().map_err(|e| e.to_string())?;

    let mut reader = std::io::BufReader::new(conn);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("bad Docker HTTP status line: {line}"))?;
    let mut chunked = false;
    loop {
        line.clear();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if line == "\r\n" || line == "\n" {
            break;
        }
        if line
            .to_ascii_lowercase()
            .starts_with("transfer-encoding: chunked")
        {
            chunked = true;
        }
    }
    let mut out = Vec::new();
    if chunked {
        loop {
            line.clear();
            reader.read_line(&mut line).map_err(|e| e.to_string())?;
            let len = usize::from_str_radix(line.trim(), 16).map_err(|e| e.to_string())?;
            if len == 0 {
                break;
            }
            let mut chunk = vec![0u8; len];
            reader.read_exact(&mut chunk).map_err(|e| e.to_string())?;
            out.extend_from_slice(&chunk);
            line.clear();
            reader.read_line(&mut line).map_err(|e| e.to_string())?;
        }
    } else {
        reader.read_to_end(&mut out).map_err(|e| e.to_string())?;
    }
    Ok((status, String::from_utf8_lossy(&out).into_owned()))
}

fn json_or_text(status: u16, body: &str) -> Result<Value, crate::RuntimeError> {
    if !(200..300).contains(&status) {
        return fail(format!("Docker API HTTP {status}: {body}"));
    }
    ok(Value::str(body))
}

pub(crate) fn call(name: &str, args: &[Value]) -> Result<Value, crate::RuntimeError> {
    let f = name.strip_prefix("std::docker::").unwrap_or(name);
    match f {
        "ping" => {
            let (s, b) = request("GET", "/_ping", None).map_err(err)?;
            json_or_text(s, &b)
        }
        "version" => {
            let (s, b) = request("GET", "/version", None).map_err(err)?;
            json_or_text(s, &b)
        }
        "images_list" => {
            let (s, b) = request("GET", "/v1.57/images/json", None).map_err(err)?;
            json_or_text(s, &b)
        }
        "containers_list" => {
            let all = match args.first() {
                Some(Value::Bool(b)) => *b,
                None => false,
                Some(_) => return Err(err("std.docker.containers_list: all must be a Bool")),
            };
            let (s, b) =
                request("GET", &format!("/v1.57/containers/json?all={all}"), None).map_err(err)?;
            json_or_text(s, &b)
        }
        "container_create" => {
            if args.len() < 2 {
                return Err(err("std.docker.container_create takes image and cmd"));
            }
            let image = want_str(&args[0])?;
            let Value::Vec(cmd) = &args[1] else {
                return Err(err("std.docker.container_create: cmd must be a List[Text]"));
            };
            let cmd: Vec<String> = cmd
                .snapshot()
                .iter()
                .map(|v| want_str(v))
                .collect::<Result<_, _>>()?;
            let mut env = Vec::new();
            if let Some(Value::Vec(items)) = args.get(2) {
                for v in items.snapshot() {
                    env.push(want_str(&v)?);
                }
            }
            let mut body = serde_json::json!({ "Image": image, "Cmd": cmd });
            if !env.is_empty() {
                body["Env"] = serde_json::json!(env);
            }
            let (s, b) = request(
                "POST",
                "/v1.57/containers/create",
                Some(body.to_string().as_bytes()),
            )
            .map_err(err)?;
            json_or_text(s, &b)
        }
        "container_start" | "container_wait" | "container_remove" | "container_logs" => {
            if args.is_empty() {
                return Err(err(format!("std.docker.{f} takes a container id")));
            }
            let id = want_str(&args[0])?;
            let (method, path) = match f {
                "container_start" => ("POST", format!("/v1.57/containers/{id}/start")),
                "container_wait" => ("POST", format!("/v1.57/containers/{id}/wait")),
                "container_remove" => ("DELETE", format!("/v1.57/containers/{id}?force=1")),
                _ => (
                    "GET",
                    format!("/v1.57/containers/{id}/logs?stdout=1&stderr=1"),
                ),
            };
            let (s, b) = request(method, &path, None).map_err(err)?;
            json_or_text(s, &b)
        }
        _ => Err(err(format!("std.docker has no function `{f}`"))),
    }
}
