//! `telvax serve` and the server half of bundled binaries.

use std::collections::BTreeMap;
use std::sync::Arc;

use telvax_hir::hir;
use telvax_runtime::Interp;
use telvax_server::{EventStream, HandlerError, Reply, reply_handler};

use crate::{CliError, failed};

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub host: String,
    pub port: u16,
    pub seed: Option<String>,
    pub live: bool,
    pub allow: telvax_runtime::Caps,
    /// The interpreter's call depth limit; `0` keeps the default or `TELVAX_MAX_DEPTH`.
    pub max_depth: usize,
    pub quantize: telvax_hir::Quantization,
    pub device: telvax_runtime::Device,
    /// Serve `GET /metrics`.
    pub metrics: bool,
    /// Write one log line per request.
    pub log: Option<telvax_server::LogFormat>,
    /// The lowest level of a request line that is written.
    pub log_level: telvax_server::LogLevel,
    /// Origins allowed by CORS.
    pub cors: Option<Vec<String>>,
    pub rate_limit: Option<telvax_server::RateLimit>,
    pub security_headers: bool,
    pub trust_proxy: bool,
    /// Add `x-process-time-ms` to every answer.
    pub process_time: bool,
    /// How long a stopping server waits for its requests and tasks.
    pub shutdown_wait: std::time::Duration,
    /// How the errors of the server are written.
    pub error_format: telvax_server::ErrorFormat,
    /// A folder whose files are served for the paths that no endpoint takes (`static:`, `--static`).
    pub static_dir: Option<std::path::PathBuf>,
    /// The name of the service in the spans, when `OTEL_SERVICE_NAME` does not give one: the program's file.
    pub service_name: Option<String>,
}

/// The `serve:` block of a program with the lines that read the environment filled in: the value of
/// the variable, or the default when it is unset or empty, and no line when there is neither. A
/// variable that the option would refuse stops the start, naming the variable and the option.
pub fn block(program: &hir::Program) -> Result<Vec<(String, hir::FieldDefault)>, CliError> {
    let mut out = program.serve.clone();
    for e in &program.serve_env {
        let set = std::env::var(&e.var).ok().filter(|v| !v.is_empty());
        let Some(text) = set.clone().or_else(|| e.default.clone()) else {
            continue;
        };
        let refuse = |why: String| {
            failed(format!(
                "serve: {}={text:?} is not a value of `{}`: {why}",
                e.var, e.option
            ))
        };
        let value = match e.option.as_str() {
            "metrics" | "security_headers" | "process_time_header" | "trust_proxy" => {
                if text == "1" || text.eq_ignore_ascii_case("true") {
                    hir::FieldDefault::Bool(true)
                } else {
                    continue;
                }
            }
            "shutdown_wait" => match text.trim().parse::<i64>() {
                Ok(n) if n >= 0 => hir::FieldDefault::Int(n),
                _ => return refuse("a number of seconds".to_string()),
            },
            "log_format" => match log_format(&text) {
                Ok(_) => hir::FieldDefault::Text(text.clone()),
                Err(CliError::Failed(m)) => return refuse(m),
                Err(e) => return Err(e),
            },
            "log_level" => match log_level(&text) {
                Ok(_) => hir::FieldDefault::Text(text.clone()),
                Err(CliError::Failed(m)) => return refuse(m),
                Err(e) => return Err(e),
            },
            "error_format" => match error_format(&text) {
                Ok(_) => hir::FieldDefault::Text(text.clone()),
                Err(CliError::Failed(m)) => return refuse(m),
                Err(e) => return Err(e),
            },
            "rate_limit" => match rate_limit(&text) {
                Ok(_) => hir::FieldDefault::Text(text.clone()),
                Err(CliError::Failed(m)) => return refuse(m),
                Err(e) => return Err(e),
            },
            _ => hir::FieldDefault::Text(text.clone()),
        };
        out.retain(|(n, _)| *n != e.option);
        out.push((e.option.clone(), value));
    }
    Ok(out)
}

impl Options {
    /// Parses `--port N`, `--host H`, `--seed FILE`, `--live`, `--allow LIST`, `--metrics` and
    /// `--log-format json|text`, `--log-level LEVEL`, `--cors ORIGINS`, `--rate-limit N/unit`, `--security-headers` and
    /// `--trust-proxy`. Each option after `--allow` that is not about where the program runs can
    /// also be a line of the `serve:` block of the program (`block`), or come from an environment
    /// variable (`TELVAX_METRICS`, `TELVAX_LOG_FORMAT`, `TELVAX_LOG_LEVEL`, `TELVAX_CORS`, `TELVAX_RATE_LIMIT`,
    /// `TELVAX_SECURITY_HEADERS`, `TELVAX_TRUST_PROXY`); the order is block, variable, flag.
    pub fn parse(
        default_host: &str,
        flags: &[&str],
        block: &[(String, hir::FieldDefault)],
    ) -> Result<Options, CliError> {
        // The `serve:` block comes first: the variables and the flags override it.
        let text = |name: &str| {
            block.iter().find_map(|(n, v)| match v {
                hir::FieldDefault::Text(t) if n == name => Some(t.as_str()),
                _ => None,
            })
        };
        let on = |name: &str| {
            block
                .iter()
                .any(|(n, v)| n == name && *v == hir::FieldDefault::Bool(true))
        };
        let mut opts = Options {
            host: default_host.to_string(),
            port: 8080,
            seed: None,
            live: false,
            allow: telvax_runtime::Caps::ALL,
            max_depth: 0,
            quantize: telvax_hir::Quantization::None,
            device: telvax_runtime::Device::Cpu,
            metrics: on("metrics") || env_flag("TELVAX_METRICS"),
            log: match std::env::var("TELVAX_LOG_FORMAT") {
                Ok(v) if !v.is_empty() => Some(log_format(&v)?),
                _ => text("log_format").map(log_format).transpose()?,
            },
            log_level: match std::env::var("TELVAX_LOG_LEVEL") {
                Ok(v) if !v.is_empty() => log_level(&v)?,
                _ => text("log_level")
                    .map(log_level)
                    .transpose()?
                    .unwrap_or_default(),
            },
            cors: std::env::var("TELVAX_CORS")
                .ok()
                .filter(|v| !v.is_empty())
                .or_else(|| text("cors").map(String::from))
                .map(|v| origins(&v)),
            rate_limit: match std::env::var("TELVAX_RATE_LIMIT") {
                Ok(v) if !v.is_empty() => Some(rate_limit(&v)?),
                _ => text("rate_limit").map(rate_limit).transpose()?,
            },
            security_headers: on("security_headers") || env_flag("TELVAX_SECURITY_HEADERS"),
            trust_proxy: on("trust_proxy") || env_flag("TELVAX_TRUST_PROXY"),
            process_time: on("process_time_header") || env_flag("TELVAX_PROCESS_TIME_HEADER"),
            service_name: None,
            static_dir: std::env::var("TELVAX_STATIC")
                .ok()
                .filter(|v| !v.is_empty())
                .or_else(|| text("static").map(String::from))
                .map(std::path::PathBuf::from),
            shutdown_wait: match std::env::var("TELVAX_SHUTDOWN_WAIT") {
                Ok(v) if !v.is_empty() => shutdown_wait(&v)?,
                _ => match block.iter().find(|(n, _)| n == "shutdown_wait") {
                    Some((_, hir::FieldDefault::Int(n))) => {
                        std::time::Duration::from_secs((*n).max(0) as u64)
                    }
                    _ => std::time::Duration::from_secs(30),
                },
            },
            error_format: match std::env::var("TELVAX_ERROR_FORMAT") {
                Ok(v) if !v.is_empty() => error_format(&v)?,
                _ => text("error_format")
                    .map(error_format)
                    .transpose()?
                    .unwrap_or(telvax_server::ErrorFormat::Telvax),
            },
        };
        let mut it = flags.iter();
        while let Some(flag) = it.next() {
            if *flag == "--live" {
                opts.live = true;
                continue;
            }
            if *flag == "--metrics" {
                opts.metrics = true;
                continue;
            }
            if *flag == "--security-headers" {
                opts.security_headers = true;
                continue;
            }
            if *flag == "--trust-proxy" {
                opts.trust_proxy = true;
                continue;
            }
            if *flag == "--process-time-header" {
                opts.process_time = true;
                continue;
            }
            if *flag == "--allow" {
                let (c, _) = crate::take_allow(&["--allow", it.next().copied().unwrap_or("")])?;
                opts.allow = c;
                continue;
            }
            if *flag == "--max-depth" {
                let (d, _) =
                    crate::take_max_depth(&["--max-depth", it.next().copied().unwrap_or("")])?;
                opts.max_depth = d;
                continue;
            }
            if *flag == "--quantize" {
                let (q, _) =
                    crate::take_quantize(&["--quantize", it.next().copied().unwrap_or("")])?;
                opts.quantize = q;
                continue;
            }
            if *flag == "--device" {
                let (d, _) = crate::take_device(&["--device", it.next().copied().unwrap_or("")])?;
                opts.device = d;
                continue;
            }
            match (*flag, it.next()) {
                ("--port", Some(p)) => {
                    opts.port = p
                        .parse()
                        .or_else(|_| failed(format!("invalid port `{p}`")))?
                }
                ("--host", Some(h)) => opts.host = h.to_string(),
                ("--seed", Some(f)) => opts.seed = Some(f.to_string()),
                ("--log-format", Some(f)) => opts.log = Some(log_format(f)?),
                ("--log-level", Some(f)) => opts.log_level = log_level(f)?,
                ("--cors", Some(f)) => opts.cors = Some(origins(f)),
                ("--rate-limit", Some(f)) => opts.rate_limit = Some(rate_limit(f)?),
                ("--shutdown-wait", Some(f)) => opts.shutdown_wait = shutdown_wait(f)?,
                ("--error-format", Some(f)) => opts.error_format = error_format(f)?,
                ("--static", Some(f)) => opts.static_dir = Some(std::path::PathBuf::from(f)),
                _ => return Err(CliError::Usage),
            }
        }
        Ok(opts)
    }
}

impl Options {
    /// Reads the folder of `static` relative to `base` (the directory of the program), and checks that it is
    /// one, so a typo stops the start instead of answering 404 for every file.
    pub fn resolve_static(&mut self, base: &std::path::Path) -> Result<(), CliError> {
        if let Some(dir) = self.static_dir.take() {
            let dir = if dir.is_absolute() {
                dir
            } else {
                base.join(dir)
            };
            if !dir.is_dir() {
                return failed(format!(
                    "serve: the static folder `{}` does not exist or is not a folder",
                    dir.display()
                ));
            }
            self.static_dir = Some(dir);
        }
        Ok(())
    }
}

/// Seconds to wait for the work in progress when the server is stopped.
fn shutdown_wait(seconds: &str) -> Result<std::time::Duration, CliError> {
    match seconds.trim().parse::<u64>() {
        Ok(n) => Ok(std::time::Duration::from_secs(n)),
        Err(_) => failed(format!(
            "--shutdown-wait takes a number of seconds, not `{seconds}`"
        )),
    }
}

/// Whether an environment variable is set to `1` or `true`.
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// `*` or origins separated by commas.
fn origins(list: &str) -> Vec<String> {
    list.split(',')
        .map(|o| o.trim().trim_end_matches('/').to_string())
        .filter(|o| !o.is_empty())
        .collect()
}

/// `100/min`: a count, then `second`, `minute` or `hour` (or `s`, `m`, `h`).
fn rate_limit(spec: &str) -> Result<telvax_server::RateLimit, CliError> {
    let bad = || {
        failed(format!(
            "--rate-limit takes a count and a unit, such as `100/minute`, not `{spec}`"
        ))
    };
    let Some((count, unit)) = spec.split_once('/') else {
        return bad();
    };
    let seconds = match unit {
        "s" | "sec" | "second" => 1,
        "m" | "min" | "minute" => 60,
        "h" | "hour" => 3600,
        _ => return bad(),
    };
    match count.trim().parse::<u32>() {
        Ok(max) if max > 0 => Ok(telvax_server::RateLimit {
            max,
            window: std::time::Duration::from_secs(seconds),
        }),
        _ => bad(),
    }
}

fn error_format(name: &str) -> Result<telvax_server::ErrorFormat, CliError> {
    match name {
        "telvax" => Ok(telvax_server::ErrorFormat::Telvax),
        "detail" => Ok(telvax_server::ErrorFormat::Detail),
        other => failed(format!(
            "--error-format takes `telvax` or `detail`, not `{other}`"
        )),
    }
}

fn log_format(name: &str) -> Result<telvax_server::LogFormat, CliError> {
    match name {
        "json" => Ok(telvax_server::LogFormat::Json),
        "text" => Ok(telvax_server::LogFormat::Text),
        other => failed(format!(
            "--log-format takes `json` or `text`, not `{other}`"
        )),
    }
}

fn log_level(name: &str) -> Result<telvax_server::LogLevel, CliError> {
    use telvax_server::LogLevel;
    match name {
        "debug" => Ok(LogLevel::Debug),
        "info" => Ok(LogLevel::Info),
        "warn" => Ok(LogLevel::Warn),
        "error" => Ok(LogLevel::Error),
        other => failed(format!(
            "--log-level takes `debug`, `info`, `warn` or `error`, not `{other}`"
        )),
    }
}

/// Loads `{"collection": .., "id": .., "text": ..}` lines into every database the program opened.
fn seed(interp: &Interp, path: &str) -> Result<usize, CliError> {
    let data =
        std::fs::read_to_string(path).or_else(|e| failed(format!("cannot read `{path}`: {e}")))?;
    let dbs = interp.dbs();
    let mut n = 0;
    for (i, line) in data
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let doc: serde_json::Value =
            serde_json::from_str(line).or_else(|e| failed(format!("{path}:{}: {e}", i + 1)))?;
        let field = |k: &str| doc[k].as_str().map(str::to_string);
        let (Some(col), Some(id), Some(text)) = (field("collection"), field("id"), field("text"))
        else {
            return failed(format!(
                "{path}:{}: expected string fields `collection`, `id`, `text`",
                i + 1
            ));
        };
        let vector = interp.embed(&text).or_else(|e| failed(e.to_string()))?;
        for db in &dbs {
            db.insert(&col, &id, &text, vector.clone())
                .or_else(|e| failed(e.to_string()))?;
        }
        n += 1;
    }
    Ok(n)
}

/// The span of this server for a request, kept for the export when there is one: the method and the route as its
/// name, the path and the status as attributes, and the reason of a runtime error.
fn record_server_span(
    ctx: &telvax_runtime::trace::TraceContext,
    start: u128,
    request: &telvax_runtime::RequestInfo,
    route: &str,
    reply: &Result<telvax_runtime::EndpointReply, telvax_runtime::EndpointError>,
) {
    use telvax_runtime::trace::AttrValue::{Int, Text};
    if !telvax_runtime::trace::exporting() {
        return;
    }
    let status = match reply {
        Ok(r) => r.status,
        Err(e) => e.status,
    };
    telvax_runtime::trace::record(telvax_runtime::trace::Span {
        trace_id: ctx.trace_id.clone(),
        span_id: ctx.span_id.clone(),
        parent_span_id: ctx.parent_span_id.clone(),
        name: format!("{} {route}", request.method),
        kind: 2,
        start_unix_nanos: start,
        end_unix_nanos: telvax_runtime::trace::now_unix_nanos(),
        attributes: vec![
            ("http.request.method".into(), Text(request.method.clone())),
            ("url.path".into(), Text(request.path.clone())),
            ("http.route".into(), Text(route.to_string())),
            ("http.response.status_code".into(), Int(i64::from(status))),
        ],
        error: match reply {
            Err(e) if status >= 500 => Some(e.log.clone().unwrap_or_else(|| e.message.clone())),
            _ => None,
        },
    });
}

/// Calls each function of `on_error` with the request, the route and the message of a runtime error. A function
/// that fails is written to the standard error; it changes nothing of the answer.
fn report_error(
    interp: &Interp,
    hooks: &[String],
    request: &telvax_runtime::RequestInfo,
    route: &str,
    reason: &str,
) {
    for hook in hooks {
        let args = vec![
            telvax_runtime::Value::Native(telvax_runtime::Native::Request(Arc::new(
                request.clone(),
            ))),
            telvax_runtime::Value::str(route),
            telvax_runtime::Value::str(reason),
        ];
        match interp.call(hook, args) {
            Ok(telvax_runtime::Value::Err(e)) => eprintln!("on_error: {hook} failed: {e}"),
            Err(e) => eprintln!("on_error: {hook} failed: {e}"),
            Ok(_) => {}
        }
    }
}

/// Serves the `@endpoint` functions of `program` until Ctrl-C / SIGTERM.
pub fn run(
    program: hir::Program,
    opts: &Options,
    cluster: Option<(Vec<String>, crate::bundle::Bundle)>,
) -> Result<(), CliError> {
    let on_start = program.on_start.clone();
    if let Some(endpoint) = telvax_runtime::trace::endpoint_from_env() {
        let service = std::env::var("OTEL_SERVICE_NAME")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| opts.service_name.clone())
            .unwrap_or_else(|| "telvax".into());
        eprintln!("tracing: spans of `{service}` go to {endpoint}");
        telvax_runtime::trace::start_export(endpoint, service);
    }
    let on_error = Arc::new(program.on_error.clone());
    let middleware_names = program.middleware.clone();
    let routes = telvax_server::routes(&program);
    if routes.is_empty() {
        return failed("no `@endpoint` functions found, nothing to serve");
    }
    // A service runs other people's requests: it must never start another program on the host.
    // `std.process.run` continua proibido em `serve` por padrão; uma allowlist explícita
    // (`TELVAX_TOOL_ALLOWLIST=cmd1,cmd2`) habilita ferramentas de agente com segurança (#708).
    let tools_enabled = std::env::var("TELVAX_TOOL_ALLOWLIST").is_ok_and(|v| !v.trim().is_empty());
    let allow = if tools_enabled {
        opts.allow
    } else {
        opts.allow.without(telvax_runtime::Capability::Process)
    };
    let max_depth = opts.max_depth;
    let threads = std::env::var("TELVAX_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
        .clamp(1, 64);
    let mut pool: Vec<Interp> = Vec::with_capacity(threads);
    for _ in 0..threads {
        let mut it = Interp::with_caps(program.clone(), opts.live, allow)
            .or_else(|e| failed(e.to_string()))?;
        it.set_max_depth(max_depth);
        it.set_quantization(opts.quantize);
        it.set_device(opts.device);
        pool.push(it);
    }
    let (first, rest) = pool.split_first_mut().unwrap();
    for other in rest {
        other.share_globals_from(first);
    }
    let pool: Vec<Arc<Interp>> = pool.into_iter().map(Interp::into_shared).collect();
    let interp = pool[0].clone();
    if let Some((workers, image)) = cluster {
        crate::attach_cluster(&interp, workers, &image)?;
        eprintln!("std::dist::map runs on the cluster");
    }
    if opts.live {
        eprintln!("live mode: using the real Ollama / OpenAI / PostgreSQL services");
    }
    if let Some(path) = &opts.seed {
        let mut n = 0;
        for it in &pool {
            n = seed(it, path)?;
        }
        eprintln!("seeded {n} document(s) from {path}");
    }
    if threads > 1 {
        eprintln!("TELVAX_THREADS={threads} worker interpreters sharing globals");
    }

    let next_worker = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut handlers = BTreeMap::new();
    for route in &routes {
        let idx = next_worker.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % pool.len();
        let (interp, name) = (pool[idx].clone(), route.name.clone());
        let (on_error, route_path) = (on_error.clone(), route.path.clone());
        handlers.insert(
            route.name.clone(),
            reply_handler(move |call| {
                let (interp, name) = (interp.clone(), name.clone());
                let (on_error, route_path) = (on_error.clone(), route_path.clone());
                let interp2 = interp.clone();
                async move {
                    // The evaluator is synchronous and may be CPU-heavy; keep it off the async workers.
                    tokio::task::spawn_blocking(move || {
                        let request = telvax_runtime::RequestInfo {
                            method: call.request.method,
                            path: call.request.path,
                            headers: call.request.headers,
                            body: call.request.body,
                            form: call.request.form,
                            uploads: call
                                .request
                                .uploads
                                .into_iter()
                                .map(|u| {
                                    Arc::new(telvax_runtime::UploadInfo {
                                        name: u.name,
                                        filename: u.filename,
                                        content_type: u.content_type,
                                        data: Arc::new(u.data),
                                    })
                                })
                                .collect(),
                        };
                        let ctx =
                            telvax_runtime::trace::TraceContext::from_headers(&request.headers);
                        let span_ctx = ctx.clone();
                        let start = telvax_runtime::trace::now_unix_nanos();
                        let reply = telvax_runtime::trace::with_context(ctx, || {
                            let reply = interp.call_endpoint_reply(
                                &name,
                                &call.params,
                                &call.payload,
                                &request,
                            );
                            // A runtime error (the reason the client does not see) goes to the functions of
                            // `on_error`, on this thread, so their own log lines have the trace of the request.
                            if let Err(e) = &reply
                                && let Some(reason) = &e.log
                            {
                                report_error(&interp, &on_error, &request, &route_path, reason);
                            }
                            reply
                        });
                        record_server_span(&span_ctx, start, &request, &route_path, &reply);
                        reply
                    })
                    .await
                    .map_err(|e| HandlerError::internal(format!("handler panicked: {e}")))?
                    .map(|r| {
                        let events = r.events.map(|producer| start_events(&interp2, producer));
                        Reply {
                            status: r.status,
                            headers: r.headers,
                            body: r.body,
                            raw: r.raw,
                            events,
                        }
                    })
                    .map_err(|e| HandlerError {
                        status: e.status,
                        message: e.message,
                        log: e.log,
                    })
                }
            }),
        );
    }
    // The functions of `on_start`, in order, before the port is opened; a failure stops the start.
    for name in &on_start {
        match interp.call(name, Vec::new()) {
            Ok(telvax_runtime::Value::Err(message)) => {
                return failed(format!("on_start: {name} failed: {message}"));
            }
            Ok(_) => {}
            Err(e) => return failed(format!("on_start: {name} failed: {e}")),
        }
    }
    telvax_runtime::set_log(
        opts.log == Some(telvax_server::LogFormat::Json),
        opts.log_level as u8,
    );
    let draining = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let middleware: Vec<telvax_server::Middleware> = middleware_names
        .iter()
        .map(|name| middleware_handler(&interp, name))
        .collect();
    let layers = telvax_server::Options {
        metrics: opts.metrics,
        log: opts.log,
        log_level: opts.log_level,
        counters: Some(Arc::new(telvax_runtime::counters)),
        gauges: Some(Arc::new(telvax_runtime::gauges)),
        cors: opts.cors.clone(),
        rate_limit: opts.rate_limit,
        security_headers: opts.security_headers,
        trust_proxy: opts.trust_proxy,
        process_time: opts.process_time,
        draining: Some(draining.clone()),
        error_format: opts.error_format,
        middleware,
        static_dir: opts.static_dir.clone(),
    };
    let app = telvax_server::router_with(&routes, handlers, &layers)
        .or_else(|e| failed(e.to_string()))?;

    let _pool = pool;
    let rt = tokio::runtime::Runtime::new().or_else(|e| failed(e.to_string()))?;
    rt.block_on(async {
        let addr = (opts.host.as_str(), opts.port);
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .or_else(|e| failed(format!("cannot bind {}:{}: {e}", opts.host, opts.port)))?;
        for r in &routes {
            eprintln!(
                "  {:?} http://{}:{}{}",
                r.method, opts.host, opts.port, r.path
            );
        }
        eprintln!(
            "listening on http://{}:{} (Ctrl-C to stop)",
            opts.host, opts.port
        );
        // The first signal starts the stop: `/healthz` says so, no new connection is taken, and the
        // requests in progress are finished. The wait for all of it, and then for the background
        // tasks, is limited, and a second signal ends it at once.
        let (stopped, first_signal) = tokio::sync::oneshot::channel::<()>();
        let flag = draining.clone();
        let signal = async move {
            shutdown_signal().await;
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = stopped.send(());
        };
        let mut server = Box::pin(std::future::IntoFuture::into_future(
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .with_graceful_shutdown(signal),
        ));
        let wait = opts.shutdown_wait;
        let give_up = async {
            let _ = first_signal.await;
            eprintln!(
                "stopping: waiting up to {}s for the work in progress",
                wait.as_secs()
            );
            tokio::select! {
                () = tokio::time::sleep(wait) => {}
                () = shutdown_signal() => {}
            }
        };
        let cut_requests = tokio::select! {
            r = &mut server => {
                r.or_else(|e| failed(e.to_string()))?;
                false
            }
            () = give_up => true,
        };
        if !draining.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        let deadline = std::time::Instant::now() + wait;
        let mut tasks = interp.background_tasks();
        while tasks > 0 && !cut_requests && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            tasks = interp.background_tasks();
        }
        if cut_requests || tasks > 0 {
            return failed(format!(
                "stopped with {} background task(s) unfinished{}",
                tasks,
                if cut_requests {
                    " and requests cut"
                } else {
                    ""
                }
            ));
        }
        telvax_runtime::trace::flush();
        eprintln!("stopped");
        Ok(())
    })
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// Runs the producer of a `Response.events` answer on a blocking thread, feeding a bounded channel
/// that the server reads: a slow client slows the producer down. If the producer fails, the stream
/// ends with an `error` event.
/// A `@middleware` function of the program as the server calls it: the request, and `next` for the rest
/// of the chain.
fn middleware_handler(interp: &Arc<Interp>, name: &str) -> telvax_server::Middleware {
    use telvax_server::{Forwarded, Kept, MiddlewareAnswer, Reply};
    let (interp, name) = (interp.clone(), name.to_string());
    Arc::new(move |request, next| {
        // A middleware runs before the body is read: it sees the method, the path and the headers.
        let info = telvax_runtime::RequestInfo {
            method: request.method,
            path: request.path,
            headers: request.headers,
            ..Default::default()
        };
        let next = telvax_runtime::NextFn(Arc::new(Box::new(move |_| {
            let Forwarded {
                status,
                headers,
                kept,
            } = next()?;
            Ok(telvax_runtime::ResponseVal {
                status: i64::from(status),
                headers,
                body: telvax_runtime::Value::Unit,
                raw: None,
                events: None,
                forward: Some(telvax_runtime::Forward(kept.0)),
            })
        })));
        let answer = interp
            .call_middleware(&name, &info, next)
            .map_err(|e| format!("middleware `{name}`: {}", e.message))?;
        // `call_middleware` checked the status.
        let status = answer.status as u16;
        Ok(match answer.forward {
            Some(forward) => MiddlewareAnswer::Forward {
                status,
                headers: answer.headers,
                kept: Kept(forward.0),
            },
            None => MiddlewareAnswer::Reply(Reply {
                status,
                headers: answer.headers,
                body: answer.body.to_json(),
                raw: answer.raw,
                events: answer.events.map(|p| start_events(&interp, p)),
            }),
        })
    })
}

fn start_events(interp: &Arc<Interp>, producer: telvax_runtime::Value) -> EventStream {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(16);
    let interp = interp.clone();
    tokio::task::spawn_blocking(move || {
        let sender = tx.clone();
        let send: telvax_runtime::EventSink =
            Arc::new(move |event| sender.blocking_send(event).is_ok());
        if let Err(e) = interp.run_events(&producer, send) {
            let data = e.to_string().replace('\n', " ");
            let _ = tx.blocking_send(format!("event: error\ndata: {data}\n\n"));
        }
    });
    EventStream::new(rx)
}
