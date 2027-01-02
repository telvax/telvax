use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const TELVAX: &str = env!("CARGO_BIN_EXE_telvax");

const APP: &str = r#"
type In:
    name: Text

type Out:
    greeting: Text

@endpoint(POST, "/hello")
fn hello(p: In) -> Result[Out, Text]:
    Ok(Out(greeting: f"hello, {p.name}!"))
"#;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("telvax-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// A scratch path for an executable written by `telvax build --serve` (`.exe` on Windows). Each
/// one is a full copy of the `telvax` binary (over a gigabyte in a debug build), so it is deleted
/// when the test ends, passing or not.
struct TempExe(PathBuf);

impl Drop for TempExe {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl AsRef<std::ffi::OsStr> for TempExe {
    fn as_ref(&self) -> &std::ffi::OsStr {
        self.0.as_os_str()
    }
}

impl AsRef<Path> for TempExe {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

fn scratch_exe(name: &str) -> TempExe {
    TempExe(scratch(&format!("{name}{}", std::env::consts::EXE_SUFFIX)))
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// The listener can accept a connection a moment before the server answers requests, so a failed
/// exchange is retried for a few seconds. The endpoints under test have no side effects.
fn post(port: u16, path: &str, body: &str) -> Option<(u16, String)> {
    for _ in 0..300 {
        if let Some(reply) = post_once(port, path, body) {
            return Some(reply);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    None
}

fn post_once(port: u16, path: &str, body: &str) -> Option<(u16, String)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .ok()?;
    let mut raw = String::new();
    s.read_to_string(&mut raw).ok()?;
    let status = raw.split_whitespace().nth(1)?.parse().ok()?;
    Some((status, raw.split("\r\n\r\n").nth(1)?.to_string()))
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_for(port: u16) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(30) {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("server did not start");
}

#[test]
fn a_bundled_binary_serves_its_program() {
    let src = scratch("hello.tvx");
    std::fs::write(&src, APP).unwrap();
    let exe = scratch_exe("hello-service");
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let port = free_port();
    let child = Command::new(&exe)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let (status, body) = post(port, "/hello", r#"{"name":"world"}"#).unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap(),
        serde_json::json!({"greeting": "hello, world!"})
    );
    assert_eq!(post(port, "/hello", r#"{"nope":1}"#).unwrap().0, 400);
}

#[test]
fn the_port_can_come_from_the_environment() {
    let src = scratch("env.tvx");
    std::fs::write(&src, APP).unwrap();
    let exe = scratch_exe("env-service");
    assert!(
        Command::new(TELVAX)
            .args(["build", "--serve"])
            .arg(&src)
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let port = free_port();
    let child = Command::new(&exe)
        .env("PORT", port.to_string())
        .env("HOST", "127.0.0.1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    assert_eq!(post(port, "/hello", r#"{"name":"env"}"#).unwrap().0, 200);
}

#[test]
fn programs_without_endpoints_are_rejected() {
    let src = scratch("noep.tvx");
    std::fs::write(
        &src,
        r#"
fn main() -> i32:
    0
"#,
    )
    .unwrap();
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(&src)
        .arg("-o")
        .arg(scratch_exe("noep"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("nothing to serve"));
}

#[test]
fn the_dockerfile_is_multi_stage_and_names_the_program() {
    let dir = scratch("docker-app");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("app.tvx");
    std::fs::write(&src, APP).unwrap();
    let exe = scratch_exe("docker-app/app");
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .arg("--dockerfile")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let docker = std::fs::read_to_string(dir.join("Dockerfile")).unwrap();
    assert_eq!(docker.matches("\nFROM ").count(), 3, "{docker}");
    // A test stage for CI, before the runtime, so a plain `docker build` still builds the service.
    let (test, runtime) = (
        docker
            .find("FROM builder AS test\nRUN telvax test .")
            .unwrap(),
        docker.find("FROM gcr.io/distroless").unwrap(),
    );
    assert!(test < runtime, "{docker}");
    assert!(
        docker.contains("ARG APP_VERSION=0.0.0-dev\nENV APP_VERSION=${APP_VERSION}"),
        "{docker}"
    );
    // Every module and embedded file is in the image, and the compiler comes from the published image.
    assert!(docker.contains("COPY . ."), "{docker}");
    assert!(docker.contains("FROM ${TELVAX_IMAGE} AS builder"));
    assert!(docker.contains("ARG TELVAX_IMAGE=ghcr.io/telvax/telvax:latest"));
    assert!(docker.contains("mkdir -p /out && telvax build --serve app.tvx -o /out/service"));
    assert!(!docker.contains("cargo build"));
    assert!(docker.contains("COPY --from=builder /out/service /service"));
    assert!(docker.contains("USER 65532:65532") && docker.contains("EXPOSE 8080"));
    assert!(docker.contains(r#"HEALTHCHECK --interval=10s --timeout=4s --start-period=10s CMD ["/service", "--healthcheck"]"#));
}

#[test]
fn a_multi_file_program_is_bundled_with_all_its_modules() {
    let dir = scratch("multi-app");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("main.tvx"),
        r#"
import util.shout

type In:
    name: Text

type Out:
    greeting: Text

@endpoint(POST, "/hello")
fn hello(p: In) -> Result[Out, Text]:
    Ok(Out(greeting: shout(p.name)))
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("util.tvx"),
        r#"
fn shout(s: Text) -> Text:
    f"{s}!"
"#,
    )
    .unwrap();
    let exe = scratch_exe("multi-service");
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(dir.join("main.tvx"))
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // The service must not read the sources again: delete them.
    std::fs::remove_dir_all(&dir).unwrap();

    let port = free_port();
    let child = Command::new(&exe)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let (status, body) = post(port, "/hello", r#"{"name":"modules"}"#).unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap(),
        serde_json::json!({"greeting": "modules!"})
    );
}

#[test]
fn errors_in_a_module_are_reported_against_that_file() {
    let dir = scratch("err-app");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("main.tvx"),
        r#"
import util.bad

fn main() -> i32:
    bad()
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("util.tvx"),
        r#"
fn bad() -> i32:
    "nope"
"#,
    )
    .unwrap();
    let out = Command::new(TELVAX)
        .arg("check")
        .arg(dir.join("main.tvx"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("util.tvx:3:5") && err.contains("expected `i32`, found `Text`"),
        "{err}"
    );
}

#[test]
fn tvpm_projects_run_against_installed_dependencies() {
    use telvax_pkg::{Project, registry};

    let root = scratch("tvpm-e2e");
    let _ = std::fs::remove_dir_all(&root);
    let (reg, lib, app, home) = (
        root.join("registry"),
        root.join("mathx"),
        root.join("app"),
        root.join("home"),
    );
    std::fs::create_dir_all(lib.join("src")).unwrap();
    std::fs::create_dir_all(app.join("src")).unwrap();
    std::fs::write(
        lib.join("telvax.toml"),
        "[package]\nname = \"mathx\"\nversion = \"1.3.0\"\n",
    )
    .unwrap();
    std::fs::write(
        lib.join("src/lib.tvx"),
        r#"
fn cube(x: Int) -> Int:
    x * x * x
"#,
    )
    .unwrap();
    registry::publish(&reg, &lib).unwrap();

    std::fs::write(
        app.join("telvax.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\nmathx = \"^1.2\"\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/main.tvx"),
        r#"
import mathx.cube

fn main() -> Int:
    cube(3) + 1
"#,
    )
    .unwrap();

    // Without a lockfile the compiler asks for `tvpm install`.
    let out = Command::new(TELVAX)
        .env("TVPM_HOME", &home)
        .arg("check")
        .arg(app.join("src/main.tvx"))
        .output()
        .unwrap();
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("tvpm install"));

    let project = Project::open(&app).unwrap();
    let r = registry::open(reg.to_str().unwrap());
    unsafe { std::env::set_var("TVPM_HOME", &home) };
    project.lock(Some(r.as_ref())).unwrap();
    project.install(Some(r.as_ref())).unwrap();

    let out = Command::new(TELVAX)
        .env("TVPM_HOME", &home)
        .args(["run"])
        .arg(app.join("src/main.tvx"))
        .arg("main")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "28");

    // The Dockerfile of a program in a package with dependencies goes to the root of the package, copies it whole and
    // installs the dependencies before the build, with the path of the program from the root.
    let exe = scratch_exe("tvpm-job");
    let out = Command::new(TELVAX)
        .env("TVPM_HOME", &home)
        .args(["build", "--bundle"])
        .arg(app.join("src/main.tvx"))
        .arg("-o")
        .arg(&exe)
        .arg("--dockerfile")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!app.join("src/Dockerfile").exists());
    let docker = std::fs::read_to_string(app.join("Dockerfile")).unwrap();
    assert!(
        docker.contains("COPY . .\n# The dependencies of the package"),
        "{docker}"
    );
    assert!(
        docker.contains("ARG TVPM_REGISTRY=\nRUN tvpm install\n"),
        "{docker}"
    );
    assert!(
        docker.contains("telvax build --bundle src/main.tvx -o /out/job"),
        "{docker}"
    );
}

const EMBED_APP: &str = r#"
type Out:
    words: u64

let lexicon = std.fs.embed("data/words.txt")

@endpoint(POST, "/count")
fn count(p: Out) -> Result[Out, Text]:
    Ok(Out(words: lexicon.split("\n").len()))
"#;

#[test]
fn embedded_files_travel_inside_the_binary() {
    let dir = scratch("embed-app");
    std::fs::create_dir_all(dir.join("data")).unwrap();
    let src = dir.join("app.tvx");
    std::fs::write(&src, EMBED_APP).unwrap();
    std::fs::write(dir.join("data/words.txt"), "good\nbad\nfine").unwrap();
    let exe = scratch_exe("embed-service");
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // The binary must not read the file again: it is gone when the server starts.
    std::fs::remove_dir_all(dir.join("data")).unwrap();

    let port = free_port();
    let child = Command::new(&exe)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let (status, body) = post(port, "/count", r#"{"words":0}"#).unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap(),
        serde_json::json!({"words": 3})
    );
}

#[test]
fn embedding_a_missing_file_or_a_computed_path_is_a_build_error() {
    let dir = scratch("embed-bad");
    std::fs::create_dir_all(&dir).unwrap();
    let build = |name: &str, source: &str| {
        let src = dir.join(name);
        std::fs::write(&src, source).unwrap();
        let out = Command::new(TELVAX)
            .args(["build", "--serve"])
            .arg(&src)
            .arg("-o")
            .arg(scratch_exe("embed-bad"))
            .output()
            .unwrap();
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let missing = build(
        "missing.tvx",
        &EMBED_APP.replace("data/words.txt", "nope.txt"),
    );
    assert!(missing.contains("cannot embed `nope.txt`"), "{missing}");
    let computed = build(
        "computed.tvx",
        &EMBED_APP.replace("\"data/words.txt\"", "\"data/\" + \"words.txt\""),
    );
    assert!(computed.contains("takes a text literal"), "{computed}");
}

#[test]
fn an_endpoint_answers_202_and_the_task_finishes_later() {
    let src = scratch("jobs.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Response

type Job:
    id: Text

type State:
    state: Text

let jobs: Map[Text, Text] = {}

async fn work(id: Text):
    await std.task.sleep(300)
    jobs.insert(id, "done")

@endpoint(POST, "/start")
fn start(job: Job) -> Result[Response, Text]:
    jobs.insert(job.id, "running")
    std.task.spawn(work(job.id))
    Ok(Response.new(State(state: "running")).status(202))

@endpoint(POST, "/status")
fn status(job: Job) -> Result[State, Text]:
    Ok(State(state: jobs.get(job.id).unwrap_or("unknown")))
"#,
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    assert_eq!(post(port, "/start", r#"{"id":"j1"}"#).unwrap().0, 202);
    let state = |port| post(port, "/status", r#"{"id":"j1"}"#).unwrap().1;
    assert!(state(port).contains("running"));
    let start = Instant::now();
    while !state(port).contains("done") {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the task never finished"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

const EVENTS_APP: &str = r#"
import std.http.Response
import std.http.Sink

type Batch:
    texts: List[Text]

@endpoint(POST, "/stream")
fn stream(input: Batch) -> Result[Response, Text]:
    fn produce(sink: Sink):
        for text in input.texts:
            sink.send(text)
        sink.event("done", "{}")
    Ok(Response.events(produce))

@endpoint(POST, "/broken")
fn broken(input: Batch) -> Result[Response, Text]:
    fn produce(sink: Sink):
        sink.send("first")
        std.test.fail("boom")
    Ok(Response.events(produce))
"#;

/// The whole answer, headers included, of a POST on a connection the server closes at the end.
fn raw_post(port: u16, path: &str, body: &str) -> String {
    for _ in 0..50 {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            if write!(
                s,
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .is_err()
            {
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
            let mut raw = String::new();
            let _ = s.read_to_string(&mut raw);
            if !raw.is_empty() {
                return raw;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("no answer");
}

#[test]
fn an_endpoint_streams_server_sent_events() {
    let src = scratch("events.tvx");
    std::fs::write(&src, EVENTS_APP).unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);

    let raw = raw_post(port, "/stream", r#"{"texts":["one","two\nlines"]}"#).to_lowercase();
    assert!(raw.starts_with("http/1.1 200"), "{raw}");
    assert!(raw.contains("content-type: text/event-stream"), "{raw}");
    assert!(raw.contains("cache-control: no-cache"), "{raw}");
    let (one, two, lines, done) = (
        raw.find("data: one\n\n").unwrap(),
        raw.find("data: two\n").unwrap(),
        raw.find("data: lines\n\n").unwrap(),
        raw.find("event: done\ndata: {}\n\n").unwrap(),
    );
    assert!(one < two && two < lines && lines < done, "{raw}");

    let raw = raw_post(port, "/broken", r#"{"texts":[]}"#);
    assert!(raw.contains("data: first\n\n"), "{raw}");
    assert!(raw.contains("event: error\ndata: "), "{raw}");
    assert!(raw.contains("boom"), "{raw}");
}

fn raw_get(port: u16, path: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut raw = String::new();
    let _ = s.read_to_string(&mut raw);
    raw
}

#[test]
fn metrics_and_json_logs_come_from_flags() {
    let src = scratch("observe.tvx");
    std::fs::write(
        &src,
        format!(
            "{APP}\n@endpoint(POST, \"/hit\")\nfn hit(p: In) -> Result[Out, Text]:\n    std.metrics.count(\"cache_hit\")\n    std.metrics.count(\"cache_hit\", 2)\n    Ok(Out(greeting: p.name))\n"
        ),
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--metrics", "--log-format", "json"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut server = Server(child);
    wait_for(port);
    assert_eq!(post(port, "/hit", r#"{"name":"a"}"#).unwrap().0, 200);

    let metrics = raw_get(port, "/metrics");
    assert!(
        metrics.contains("x-request-id:") || metrics.contains("X-Request-Id:"),
        "{metrics}"
    );
    assert!(
        metrics.contains(r#"http_requests_total{method="POST",path="/hit",status="200"} 1"#),
        "{metrics}"
    );
    assert!(metrics.contains(r#"cache_hit 3"#), "{metrics}");

    let _ = server.0.kill();
    let mut log = String::new();
    server
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut log)
        .unwrap();
    let line = log
        .lines()
        .find(|l| l.starts_with('{') && l.contains("\"/hit\""))
        .unwrap_or_else(|| panic!("no log line in {log}"));
    let line: serde_json::Value = serde_json::from_str(line).unwrap();
    assert_eq!(line["method"], "POST");
    assert_eq!(line["status"], 200);
    assert_eq!(line["request_id"].as_str().unwrap().len(), 16);
    assert!(line["ts"].as_str().unwrap().ends_with('Z'));
}

#[test]
fn a_client_over_the_rate_limit_gets_429_and_a_bad_limit_is_refused() {
    let src = scratch("limit.tvx");
    std::fs::write(&src, APP).unwrap();
    let bad = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--rate-limit", "fast"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--rate-limit takes a count and a unit"));

    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--rate-limit", "2/min", "--security-headers", "--cors", "*"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    assert_eq!(post(port, "/hello", r#"{"name":"a"}"#).unwrap().0, 200);
    assert_eq!(post(port, "/hello", r#"{"name":"a"}"#).unwrap().0, 200);
    let (status, body) = post(port, "/hello", r#"{"name":"a"}"#).unwrap();
    assert_eq!(status, 429);
    assert!(body.contains("rate limit exceeded"), "{body}");
}

#[test]
fn a_body_may_leave_out_fields_with_a_default_or_an_option() {
    let src = scratch("defaults.tvx");
    std::fs::write(
        &src,
        r#"
type Input:
    text: Text
    language: Text = "en"
    top_k: Int = -1
    note: Text?

type Output:
    text: Text
    language: Text
    top_k: Int
    note: Text

@endpoint(POST, "/echo")
fn echo(input: Input) -> Result[Output, Text]:
    Ok(Output(text: input.text, language: input.language, top_k: input.top_k, note: input.note.unwrap_or("none")))
"#,
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let (status, body) = post(port, "/echo", r#"{"text":"hi"}"#).unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(body.contains(r#""language":"en""#), "{body}");
    assert!(body.contains(r#""top_k":-1"#), "{body}");
    assert!(body.contains(r#""note":"none""#), "{body}");
    let (_, body) = post(port, "/echo", r#"{"text":"oi","language":"pt","note":"x"}"#).unwrap();
    assert!(
        body.contains(r#""language":"pt""#) && body.contains(r#""note":"x""#),
        "{body}"
    );
    // A field without a default is still required.
    let (status, body) = post(port, "/echo", r#"{"language":"pt"}"#).unwrap();
    assert_eq!(status, 400);
    assert!(
        body.contains("payload.text: missing required field"),
        "{body}"
    );
}

#[test]
fn a_bundled_server_checks_its_own_health() {
    let src = scratch("health.tvx");
    std::fs::write(&src, APP).unwrap();
    let exe = scratch_exe("health-service");
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let port = free_port();
    // Nothing listens yet: the check fails.
    let down = Command::new(&exe)
        .args(["--healthcheck", "--port", &port.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        down.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&down.stderr)
    );
    let child = Command::new(&exe)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let up = Command::new(&exe)
        .args(["--healthcheck", "--port", &port.to_string()])
        .output()
        .unwrap();
    assert!(
        up.status.success(),
        "{}",
        String::from_utf8_lossy(&up.stderr)
    );
    // The port can come from the environment, and a path that does not exist is not healthy.
    let env = Command::new(&exe)
        .arg("--healthcheck")
        .env("PORT", port.to_string())
        .output()
        .unwrap();
    assert!(env.status.success());
    let missing = Command::new(&exe)
        .args(["--healthcheck", "/nope", "--port", &port.to_string()])
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
}

#[test]
fn a_failed_background_task_can_mark_its_job_as_failed() {
    let src = scratch("spawn-error.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Response

type Job:
    id: Text

type State:
    state: Text

let jobs: Map[Text, Text] = {}
let ids: Map[Text, Text] = {}

async fn work(id: Text):
    await std.task.sleep(100)
    let nothing: Int? = None
    nothing.unwrap()

fn failed(message: Text):
    jobs.insert("j1", "failed")

@endpoint(POST, "/start")
fn start(job: Job) -> Result[Response, Text]:
    jobs.insert(job.id, "running")
    std.task.spawn(work(job.id), failed)
    Ok(Response.new(State(state: "running")).status(202))

@endpoint(POST, "/status")
fn status(job: Job) -> Result[State, Text]:
    Ok(State(state: jobs.get(job.id).unwrap_or("unknown")))
"#,
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    assert_eq!(post(port, "/start", r#"{"id":"j1"}"#).unwrap().0, 202);
    let start = Instant::now();
    loop {
        let body = post(port, "/status", r#"{"id":"j1"}"#).unwrap().1;
        if body.contains("failed") {
            break;
        }
        assert!(start.elapsed().as_secs() < 5, "never failed: {body}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[test]
fn labelled_counters_and_the_time_header_reach_the_clients() {
    let src = scratch("labels.tvx");
    std::fs::write(
        &src,
        r#"
type In:
    language: Text

type Out:
    ok: Bool

@endpoint(POST, "/seen")
fn seen(input: In) -> Result[Out, Text]:
    std.metrics.count("lbl_e2e_total", {"language": input.language})
    Ok(Out(ok: True))
"#,
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--metrics", "--process-time-header"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    for language in ["en", "en", "pt"] {
        assert_eq!(
            post(port, "/seen", &format!(r#"{{"language":"{language}"}}"#))
                .unwrap()
                .0,
            200
        );
    }
    let metrics = raw_get(port, "/metrics");
    assert!(
        metrics.contains("# TYPE lbl_e2e_total counter"),
        "{metrics}"
    );
    assert!(
        metrics.contains(r#"lbl_e2e_total{language="en"} 2"#),
        "{metrics}"
    );
    assert!(
        metrics.contains(r#"lbl_e2e_total{language="pt"} 1"#),
        "{metrics}"
    );
    assert!(
        raw_get(port, "/healthz")
            .to_lowercase()
            .contains("x-process-time-ms:")
    );
}

#[cfg(unix)]
#[test]
fn a_stopped_server_waits_for_its_tasks_but_not_for_ever() {
    let src = scratch("shutdown.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Response

type Job:
    id: Text

type State:
    state: Text

let jobs: Map[Text, Text] = {}

async fn work(id: Text):
    await std.task.sleep(1500)
    jobs.insert(id, "done")

@endpoint(POST, "/start")
fn start(job: Job) -> Result[Response, Text]:
    std.task.spawn(work(job.id))
    Ok(Response.new(State(state: "running")).status(202))
"#,
    )
    .unwrap();
    let stop = |pid: u32| {
        Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .unwrap();
    };
    for (wait, finishes) in [("30", true), ("0", false)] {
        let port = free_port();
        let mut child = Command::new(TELVAX)
            .arg("serve")
            .arg(&src)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["--shutdown-wait", wait])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        wait_for(port);
        assert_eq!(post(port, "/start", r#"{"id":"a"}"#).unwrap().0, 202);
        let started = Instant::now();
        stop(child.id());
        let status = child.wait().unwrap();
        if finishes {
            // It waited for the task, then left cleanly.
            assert!(status.success(), "{status:?}");
            assert!(started.elapsed().as_millis() >= 1000, "left too early");
        } else {
            assert_eq!(status.code(), Some(1), "{status:?}");
            assert!(started.elapsed().as_millis() < 1400, "waited for the task");
        }
    }
}

#[test]
fn errors_can_be_written_as_detail_with_422() {
    let src = scratch("detail.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Status

type In:
    text: Text
    top_k: Int = 3

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    if input.text.is_empty():
        return Err(Status.BadRequest("No text provided"))
    Ok(Out(n: input.top_k))
"#,
    )
    .unwrap();
    for (format, bad_status, expect) in [
        ("telvax", 400, "\"error\":\"invalid request\""),
        ("detail", 422, "\"detail\":[\"payload.top_k: expected Int"),
    ] {
        let port = free_port();
        let child = Command::new(TELVAX)
            .arg("serve")
            .arg(&src)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["--error-format", format])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let _server = Server(child);
        wait_for(port);
        let (status, body) = post(port, "/count", r#"{"text":"x","top_k":"many"}"#).unwrap();
        assert_eq!(status, bad_status, "{format}: {body}");
        assert!(body.contains(expect), "{format}: {body}");
        // An error the program returns keeps its status; only the key changes.
        let (status, body) = post(port, "/count", r#"{"text":""}"#).unwrap();
        assert_eq!(status, 400, "{format}: {body}");
        if format == "detail" {
            assert!(body.contains(r#"{"detail":"No text provided"}"#), "{body}");
            // The body of an unknown route is a detail too.
            let (status, body) = post(port, "/nope", "{}").unwrap();
            assert_eq!(status, 404);
            assert!(body.contains(r#"{"detail":"Not Found"}"#), "{body}");
        } else {
            assert!(body.contains(r#"{"error":"No text provided"}"#), "{body}");
        }
    }
}

const SERVE_BLOCK_APP: &str = r#"
import std.http.Status

serve:
    metrics: True
    process_time_header: True
    error_format: "detail"

type In:
    text: Text

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    Ok(Out(n: 1))
"#;

#[test]
fn a_serve_block_sets_the_options_and_a_flag_wins() {
    let src = scratch("serve-block.tvx");
    std::fs::write(&src, SERVE_BLOCK_APP).unwrap();
    for (flags, detail) in [(vec![], true), (vec!["--error-format", "telvax"], false)] {
        let port = free_port();
        let child = Command::new(TELVAX)
            .arg("serve")
            .arg(&src)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(&flags)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let _server = Server(child);
        wait_for(port);
        let (status, body) = post(port, "/count", r#"{"text":1}"#).unwrap();
        assert_eq!(
            body.contains(r#""detail""#),
            detail,
            "{flags:?}: {status} {body}"
        );
        // The block turns the metrics and the time header on without a flag.
        assert!(raw_get(port, "/metrics").contains("# TYPE"), "{flags:?}");
        assert!(
            raw_get(port, "/healthz")
                .to_lowercase()
                .contains("x-process-time-ms:")
        );
    }
}

#[test]
fn the_log_level_leaves_out_the_lines_below_it() {
    let src = scratch("log-level.tvx");
    std::fs::write(&src, "serve:\n    log_format: \"text\"\n    log_level: \"warn\"\n\n".to_string() + &SERVE_BLOCK_APP.replace("serve:\n    metrics: True\n    process_time_header: True\n    error_format: \"detail\"\n", "")).unwrap();
    // The block says `warn`; the flag says `info` and wins.
    for (flags, info_lines) in [(vec![], false), (vec!["--log-level", "info"], true)] {
        let port = free_port();
        let log = scratch("log-level.log");
        let child = Command::new(TELVAX)
            .arg("serve")
            .arg(&src)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(&flags)
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let server = Server(child);
        wait_for(port);
        post(port, "/count", r#"{"text":"a"}"#).unwrap();
        post(port, "/nope", "{}").unwrap();
        drop(server);
        let lines = std::fs::read_to_string(&log).unwrap();
        assert!(lines.contains("warn POST /nope 404"), "{flags:?}: {lines}");
        assert_eq!(
            lines.contains("info POST /count 200"),
            info_lines,
            "{flags:?}: {lines}"
        );
    }
}

#[test]
fn std_log_writes_in_the_format_and_at_the_level_of_the_server() {
    let src = scratch("std-log.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Status

type In:
    text: Text

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    std.log.info("counting", {"text": input.text})
    std.log.warn("slow count")
    Ok(Out(n: 1))
"#,
    )
    .unwrap();
    let port = free_port();
    let log = scratch("std-log.log");
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--log-format", "json", "--log-level", "warn"])
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    let server = Server(child);
    wait_for(port);
    post(port, "/count", r#"{"text":"a"}"#).unwrap();
    drop(server);
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&log)
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let warn = lines.iter().find(|l| l["message"] == "slow count");
    assert_eq!(warn.expect("the warn line")["level"], "warn", "{lines:?}");
    assert!(
        lines.iter().all(|l| l["message"] != "counting"),
        "{lines:?}"
    );
}

const ON_START_APP: &str = r#"
import std.http.Status

from boot import warm

fn note():
    std.metrics.count("started")

serve:
    metrics: True
    on_start: [note, warm]

type In:
    text: Text

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    Ok(Out(n: 1))
"#;

const ON_START_BOOT: &str = r#"
fn nothing():
    pass

fn warm() -> Result[(), Text]:
    std.metrics.count("started", 10)
    Ok(nothing())
"#;

#[test]
fn on_start_functions_run_in_order_before_the_server_listens() {
    let dir = scratch("on-start");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("app.tvx");
    std::fs::write(&src, ON_START_APP).unwrap();
    std::fs::write(dir.join("boot.tvx"), ON_START_BOOT).unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    // The first request finds both functions already run: 1 from `note` and 10 from `warm`.
    let metrics = raw_get(port, "/metrics");
    assert!(metrics.contains(r#"started 11"#), "{metrics}");
}

#[test]
fn a_gauge_is_listed_in_metrics_with_its_type() {
    let src = scratch("gauge.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Status

fn sizes():
    std.metrics.set("cache_size", 3)
    std.metrics.set("cache_size", 1042)
    std.metrics.set("jobs_running", 2.5, {"queue": "high"})
    std.metrics.count("started")

serve:
    metrics: True
    on_start: [sizes]

type In:
    text: Text

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    Ok(Out(n: 1))
"#,
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let metrics = raw_get(port, "/metrics");
    assert!(
        metrics.contains("# TYPE cache_size gauge\ncache_size 1042\n"),
        "{metrics}"
    );
    assert!(
        metrics.contains("# TYPE jobs_running gauge\njobs_running{queue=\"high\"} 2.5\n"),
        "{metrics}"
    );
    assert!(
        metrics.contains("# TYPE started counter\nstarted 1\n"),
        "{metrics}"
    );
}

#[test]
fn a_failing_on_start_function_stops_the_start() {
    let src = scratch("on-start-fails.tvx");
    std::fs::write(
        &src,
        r#"
import std.http.Status

fn check_config() -> Result[(), Text]:
    Err("ADMIN_TOKEN is required")

serve:
    on_start: [check_config]

type In:
    text: Text

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    Ok(Out(n: 1))
"#,
    )
    .unwrap();
    let out = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &free_port().to_string()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("on_start: check_config failed: ADMIN_TOKEN is required"),
        "{err}"
    );
}

#[test]
fn check_reports_a_wrong_on_start() {
    let src = scratch("on-start-wrong.tvx");
    for (body, expect) in [
        (
            "fn f():\n    pass\n\nserve:\n    on_start: f\n",
            "`on_start` takes a list of function names",
        ),
        (
            "serve:\n    on_start: [nowhere]\n",
            "`nowhere` is not a function of the program",
        ),
        (
            "fn f(x: Int):\n    pass\n\nserve:\n    on_start: [f]\n",
            "`f` runs at start",
        ),
        (
            "fn f() -> Int:\n    1\n\nserve:\n    on_start: [f]\n",
            "`f` runs at start",
        ),
        (
            "fn f():\n    pass\n\nserve:\n    on_start: [f, f]\n",
            "`f` is written twice in `on_start`",
        ),
        (
            "fn f():\n    pass\n\nserve:\n    on_start: [f]\n    on_start: [f]\n",
            "`on_start` is written twice in `serve:`",
        ),
    ] {
        std::fs::write(&src, body).unwrap();
        let out = Command::new(TELVAX)
            .arg("check")
            .arg(&src)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{body}");
        assert!(err.contains(expect), "{body}: {err}");
    }
}

const SERVE_ENV_APP: &str = r#"
import std.http.Status

serve:
    metrics: env("SERVE_ENV_METRICS")
    log_level: env("SERVE_ENV_LEVEL", "info")
    error_format: env("SERVE_ENV_ERRORS", "telvax")

type In:
    text: Text

type Out:
    n: Int

@endpoint(POST, "/count")
fn count(input: In) -> Result[Out, Status]:
    Ok(Out(n: 1))
"#;

#[test]
fn a_serve_block_can_read_the_environment() {
    let src = scratch("serve-env.tvx");
    std::fs::write(&src, SERVE_ENV_APP).unwrap();
    // (variables, whether /metrics is served, whether errors are `detail`)
    for (vars, metrics, detail) in [
        (vec![], false, false),
        (vec![("SERVE_ENV_METRICS", "1")], true, false),
        (
            vec![("SERVE_ENV_ERRORS", "detail"), ("SERVE_ENV_METRICS", "")],
            false,
            true,
        ),
    ] {
        let port = free_port();
        let child = Command::new(TELVAX)
            .arg("serve")
            .arg(&src)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .envs(vars.clone())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let _server = Server(child);
        wait_for(port);
        assert_eq!(
            raw_get(port, "/metrics").contains("# TYPE"),
            metrics,
            "{vars:?}"
        );
        let (_, body) = post(port, "/count", r#"{"text":1}"#).unwrap();
        assert_eq!(body.contains(r#""detail""#), detail, "{vars:?}: {body}");
    }
}

#[test]
fn a_variable_the_option_refuses_stops_the_start() {
    let src = scratch("serve-env-bad.tvx");
    std::fs::write(&src, SERVE_ENV_APP).unwrap();
    let out = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &free_port().to_string()])
        .env("SERVE_ENV_LEVEL", "loud")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(r#"serve: SERVE_ENV_LEVEL="loud" is not a value of `log_level`"#),
        "{err}"
    );
}

#[test]
fn check_reports_a_wrong_env_in_the_serve_block() {
    let src = scratch("serve-env-wrong.tvx");
    for (block, expect) in [
        (
            "    cors: env()\n",
            "`cors` reads the environment with `env(\"NAME\")`",
        ),
        (
            "    cors: env(1)\n",
            "`cors` reads the environment with `env(\"NAME\")`",
        ),
        (
            "    cors: env(\"A\", \"b\", \"c\")\n",
            "`cors` reads the environment",
        ),
        (
            "    log_format: env(\"A\", \"yaml\")\n",
            "the default of `log_format` must be",
        ),
        (
            "    metrics: env(\"A\", \"maybe\")\n",
            "the default of `metrics` must be True or False",
        ),
        ("    metrics: \"1\"\n", "`metrics` takes True or False"),
        (
            "    metrics: env(\"A\")\n    metrics: True\n",
            "`metrics` is written twice",
        ),
    ] {
        std::fs::write(&src, format!("serve:\n{block}")).unwrap();
        let out = Command::new(TELVAX)
            .arg("check")
            .arg(&src)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{block}");
        assert!(err.contains(expect), "{block}: {err}");
    }
}

const MIDDLEWARE_APP: &str = r#"
import std.http.Next
import std.http.Request
import std.http.Response
import std.http.Status

type Out:
    n: Int

type Denied:
    detail: Text

@middleware
fn version_header(req: Request, next: Next) -> Response:
    next(req).header("x-api-version", "1")

@middleware
fn admin_only(req: Request, next: Next) -> Response:
    if req.path() == "/admin" and req.header("x-admin-token") != Some("secret"):
        return Response.new(Denied(detail: "Invalid admin token")).status(401)
    next(req)

serve:
    metrics: True
    middleware: [admin_only, version_header]

@endpoint(GET, "/open")
fn open() -> Result[Out, Status]:
    Ok(Out(n: 1))

@endpoint(GET, "/admin")
fn admin() -> Result[Out, Status]:
    Ok(Out(n: 2))
"#;

fn raw_get_with(port: u16, path: &str, header: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: x\r\n{header}Connection: close\r\n\r\n"
    )
    .unwrap();
    let mut raw = String::new();
    let _ = s.read_to_string(&mut raw);
    raw.to_lowercase()
}

#[test]
fn a_middleware_of_the_program_wraps_the_routes_in_the_order_listed() {
    let src = scratch("middleware.tvx");
    std::fs::write(&src, MIDDLEWARE_APP).unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    // `version_header` adds its header to the answer of the route, and the body is the route's.
    let open = raw_get_with(port, "/open", "");
    assert!(open.starts_with("http/1.1 200"), "{open}");
    assert!(open.contains("x-api-version: 1"), "{open}");
    assert!(open.contains(r#"{"n":1}"#), "{open}");
    // `admin_only` is outside it and answers by itself: the route does not run and the header is not added.
    let denied = raw_get_with(port, "/admin", "");
    assert!(denied.starts_with("http/1.1 401"), "{denied}");
    assert!(
        denied.contains(r#"{"detail":"invalid admin token"}"#),
        "{denied}"
    );
    assert!(!denied.contains("x-api-version"), "{denied}");
    let allowed = raw_get_with(port, "/admin", "X-Admin-Token: secret\r\n");
    assert!(allowed.starts_with("http/1.1 200"), "{allowed}");
    assert!(allowed.contains("x-api-version: 1"), "{allowed}");
    // The built-in ones are outside: `/metrics` is still served (and goes through the middleware).
    assert!(raw_get(port, "/metrics").contains("# TYPE"));
}

#[test]
fn check_reports_a_wrong_middleware() {
    let src = scratch("middleware-wrong.tvx");
    let head = "import std.http.Next\nimport std.http.Request\nimport std.http.Response\n\n";
    let good = "@middleware\nfn ok(req: Request, next: Next) -> Response:\n    next(req)\n\n";
    for (body, expect) in [
        (
            format!(
                "{head}@middleware\nfn bad(req: Request) -> Response:\n    Response.new(1)\n\nserve:\n    middleware: [bad]\n"
            ),
            "a `@middleware` is written `fn bad(req: Request, next: Next) -> Response:`",
        ),
        (
            format!("{head}{good}serve:\n    middleware: [nowhere]\n"),
            "`nowhere` is not a function of the program",
        ),
        (
            format!("{head}{good}fn plain():\n    pass\n\nserve:\n    middleware: [plain]\n"),
            "`plain` is not marked `@middleware`",
        ),
        (
            format!("{head}{good}serve:\n    middleware: [ok, ok]\n"),
            "`ok` is written twice in `middleware`",
        ),
        (
            format!("{head}{good}serve:\n    middleware: ok\n"),
            "`middleware` takes a list of function names",
        ),
        (
            format!(
                "{head}@middleware(path: \"/x\")\nfn ok(req: Request, next: Next) -> Response:\n    next(req)\n"
            ),
            "`@middleware` takes no arguments",
        ),
    ] {
        std::fs::write(&src, &body).unwrap();
        let out = Command::new(TELVAX)
            .arg("check")
            .arg(&src)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{body}");
        assert!(err.contains(expect), "{body}: {err}");
    }
    // A middleware that the block does not list is a warning, not an error.
    std::fs::write(&src, format!("{head}{good}")).unwrap();
    let out = Command::new(TELVAX)
        .arg("check")
        .arg(&src)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("is a `@middleware` but is not in `middleware:`"),
        "{err}"
    );
}

#[test]
fn a_bundled_binary_keeps_the_serve_block() {
    let src = scratch("serve-block-bundle.tvx");
    std::fs::write(&src, SERVE_BLOCK_APP).unwrap();
    let exe = scratch_exe("serve-block-service");
    let out = Command::new(TELVAX)
        .args(["build", "--serve"])
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let port = free_port();
    let child = Command::new(&exe)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let (_, body) = post(port, "/count", r#"{"text":1}"#).unwrap();
    assert!(body.contains(r#""detail""#), "{body}");
    assert!(raw_get(port, "/metrics").contains("# TYPE"));
}

#[test]
fn check_reports_a_wrong_serve_block() {
    let src = scratch("serve-wrong.tvx");
    for (block, expect) in [
        (
            "    colour: True\n",
            "`colour` is not an option of `serve:`",
        ),
        ("    metrics: 3\n", "`metrics` takes True or False"),
        (
            "    log_format: \"yaml\"\n",
            "`log_format` takes \"json\" or \"text\"",
        ),
        (
            "    log_level: \"loud\"\n",
            "`log_level` takes \"debug\", \"info\", \"warn\" or \"error\"",
        ),
        (
            "    rate_limit: \"fast\"\n",
            "`rate_limit` takes a count and a unit",
        ),
        (
            "    metrics: True\n    metrics: False\n",
            "`metrics` is written twice",
        ),
    ] {
        std::fs::write(&src, format!("serve:\n{block}")).unwrap();
        let out = Command::new(TELVAX)
            .arg("check")
            .arg(&src)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{block}");
        assert!(err.contains(expect), "{block}: {err}");
    }
}

#[test]
fn a_serve_block_belongs_in_the_entry_file() {
    let dir = scratch("serve-module");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("settings.tvx"),
        "serve:\n    metrics: True\n\nfn helper():\n    pass\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.tvx"),
        "from settings import helper\n\nfn main():\n    pass\n",
    )
    .unwrap();
    let out = Command::new(TELVAX)
        .arg("check")
        .arg(dir.join("main.tvx"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(
        err.contains("`serve:` of `settings` is not used: only the block of the entry file counts"),
        "{err}"
    );
    // A test file imports the module of a service and calls its endpoint as a function.
    std::fs::write(
        dir.join("service.tvx"),
        "serve:\n    metrics: True\n\n@endpoint(GET, \"/double/{n}\")\nfn double(n: Int) -> Result[Int, Text]:\n    Ok(n * 2)\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("service_test.tvx"),
        "from service import double\n\nfn test_double():\n    assert_eq(double(21), Ok(42))\n",
    )
    .unwrap();
    let out = Command::new(TELVAX)
        .arg("test")
        .arg(dir.join("service_test.tvx"))
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
}

#[test]
fn a_bundled_job_runs_its_function_with_flags() {
    let dir = scratch("job");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("words.txt"), "from-the-file").unwrap();
    let src = dir.join("job.tvx");
    std::fs::write(
        &src,
        "# Greets `who`, `times` times.\nfn main(who: Text = \"world\", times: Int = 1) -> Result[Text, Text]:\n    if times < 0:\n        return Err(\"times must not be negative\")\n    Ok(std.text.repeat(f\"hello, {who} \", times) + std.fs.embed(\"words.txt\"))\n\nfn other() -> Int:\n    7\n",
    )
    .unwrap();
    let exe = scratch_exe("job-bin");
    let out = Command::new(TELVAX)
        .args(["build", "--bundle", src.to_str().unwrap(), "-o"])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Run from somewhere else: the program and the embedded file are inside the binary.
    let run = |args: &[&str]| {
        let o = Command::new(&exe)
            .args(args)
            .current_dir(std::env::temp_dir())
            .output()
            .unwrap();
        (
            o.status.code(),
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )
    };
    let (code, out, err) = run(&[]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains("hello, world from-the-file"), "{out}");
    let (code, out, _) = run(&["--who", "you", "--times", "2"]);
    assert!(
        code == Some(0) && out.contains("hello, you hello, you from-the-file"),
        "{out}"
    );
    // An `Err` ends with status 1 and the message; `--help` names the binary and has the description.
    let (code, _, err) = run(&["--times", "-1"]);
    assert!(
        code == Some(1) && err.contains("times must not be negative"),
        "{err}"
    );
    let (code, out, _) = run(&["--help"]);
    assert_eq!(code, Some(0));
    assert!(
        out.starts_with("usage: job-bin")
            && out.contains("Greets `who`")
            && out.contains("--times <Int>"),
        "{out}"
    );
    let (code, _, err) = run(&["--nope"]);
    assert!(
        code == Some(1) && err.contains("unknown option `--nope`"),
        "{err}"
    );
    // Another function, and one that does not exist.
    let other = scratch_exe("job-other");
    let out = Command::new(TELVAX)
        .args([
            "build",
            "--bundle",
            src.to_str().unwrap(),
            "--function",
            "other",
            "-o",
        ])
        .arg(&other)
        .output()
        .unwrap();
    assert!(out.status.success());
    let o = Command::new(&other).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "7");
    let out = Command::new(TELVAX)
        .args([
            "build",
            "--bundle",
            src.to_str().unwrap(),
            "--function",
            "nope",
            "-o",
        ])
        .arg(scratch("never"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr)
            .contains("has no function `nope` to run; it has: main, other")
    );
}

#[test]
fn on_error_gets_the_runtime_errors_of_the_endpoints() {
    let dir = scratch("on_error");
    std::fs::create_dir_all(&dir).unwrap();
    let seen = dir.join("seen.txt");
    let src = dir.join("app.tvx");
    std::fs::write(
        &src,
        format!(
            "import std.http.Request\nimport std.http.Status\n\nserve:\n    on_error: [report, broken]\n\n\
             fn report(req: Request, route: Text, message: Text):\n    match std.fs.write({seen:?}, f\"{{req.method()}} {{req.path()}} | {{route}} | {{message}}\"):\n        case Ok(_):\n            pass\n        case Err(e):\n            pass\n\n\
             fn broken(req: Request, route: Text, message: Text) -> Result[(), Text]:\n    Err(\"the reporter is down\")\n\n\
             type In:\n    n: Int\n\n\
             @endpoint(POST, \"/items\")\nfn item(p: In) -> Result[Int, Status]:\n    let xs = [1, 2, 3]\n    Ok(xs[p.n])\n\n\
             @endpoint(POST, \"/refused\")\nfn refused(p: In) -> Result[Int, Status]:\n    Err(Status.BadRequest(\"no\"))\n",
            seen = seen.to_str().unwrap()
        ),
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .args(["serve", src.to_str().unwrap(), "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut server = Server(child);
    wait_for(port);
    // An error the program chose is not reported.
    let (status, _) = post(port, "/refused", r#"{"n": 1}"#).unwrap();
    assert_eq!(status, 400);
    std::thread::sleep(Duration::from_millis(300));
    assert!(!seen.exists(), "a chosen error was reported");
    // A runtime error is: the client still gets the plain 500, the hook gets the real message.
    let (status, body) = post(port, "/items", r#"{"n": 9}"#).unwrap();
    assert_eq!(status, 500);
    assert!(
        body.contains("Internal server error") && !body.contains("index"),
        "{body}"
    );
    let start = Instant::now();
    while !seen.exists() && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let text = std::fs::read_to_string(&seen).unwrap();
    assert!(
        text.starts_with("POST /items | /items | runtime error: index out of bounds"),
        "{text}"
    );
    // A hook that fails is written to the standard error, and the server goes on.
    let (status, _) = post(port, "/items", r#"{"n": 1}"#).unwrap();
    assert_eq!(status, 200);
    let _ = server.0.kill();
    let mut err = String::new();
    server
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut err)
        .unwrap();
    assert!(
        err.contains("on_error: broken failed: the reporter is down"),
        "{err}"
    );
}

#[test]
fn spans_go_to_the_otlp_collector_named_by_the_environment() {
    // A collector that keeps the body of each request it gets.
    let collector = TcpListener::bind("127.0.0.1:0").unwrap();
    let collector_port = collector.local_addr().unwrap().port();
    let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let kept = bodies.clone();
    std::thread::spawn(move || {
        for stream in collector.incoming() {
            let Ok(mut s) = stream else { break };
            let mut data = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                data.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&data).to_string();
                if let Some((head, body)) = text.split_once("\r\n\r\n") {
                    let len: usize = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap_or(0))
                        })
                        .unwrap_or(0);
                    if body.len() >= len {
                        kept.lock().unwrap().push(format!(
                            "{}\n{}",
                            head.lines().next().unwrap_or(""),
                            body
                        ));
                        break;
                    }
                }
            }
            let _ =
                s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}");
        }
    });
    let src = scratch("traced.tvx");
    std::fs::write(&src, APP).unwrap();
    let port = free_port();
    let _server = Server(
        Command::new(TELVAX)
            .args(["serve", src.to_str().unwrap(), "--port", &port.to_string()])
            .env(
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                format!("http://127.0.0.1:{collector_port}"),
            )
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for(port);
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let body = r#"{"name": "Ana"}"#;
    write!(
        s,
        "POST /hello HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\ntraceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reply = String::new();
    s.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    // The spans are sent every 2 seconds.
    let start = Instant::now();
    while bodies.lock().unwrap().is_empty() && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let sent = bodies.lock().unwrap().join("\n");
    assert!(sent.starts_with("POST /v1/traces"), "{sent}");
    let json: serde_json::Value = serde_json::from_str(sent.split_once('\n').unwrap().1).unwrap();
    let resource = &json["resourceSpans"][0];
    assert_eq!(
        resource["resource"]["attributes"][0]["value"]["stringValue"],
        "traced"
    );
    let span = &resource["scopeSpans"][0]["spans"][0];
    assert_eq!(span["name"], "POST /hello");
    assert_eq!(span["kind"], 2);
    assert_eq!(span["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_eq!(span["parentSpanId"], "00f067aa0ba902b7");
}

const ORDERED_APP: &str = r#"
type In:
    name: Text

type Out:
    zeta: Int
    alpha: Text
    name: Text

@endpoint(POST, "/order")
fn order(p: In) -> Result[Out, Text]:
    Ok(Out(alpha: "a", name: p.name, zeta: 1))
"#;

/// The answer of an endpoint has the fields in the order of the type, whatever order the program wrote them in.
#[test]
fn an_answer_keeps_the_fields_in_the_order_of_the_type() {
    let src = scratch("order.tvx");
    std::fs::write(&src, ORDERED_APP).unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let (status, body) = post(port, "/order", r#"{"name":"x"}"#).unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, r#"{"zeta":1,"alpha":"a","name":"x"}"#);
}

/// A service reads the cookie the browser sent and sets two, end to end through `telvax serve`.
#[test]
fn a_service_reads_and_sets_cookies() {
    let src = scratch("cookies.tvx");
    std::fs::write(
        &src,
        "from std.http import Request, Response\n\ntype Seen:\n    session: Text\n\n@endpoint(GET, \"/visit\")\nfn visit(req: Request) -> Result[Response, Text]:\n    let session = req.cookie(\"session\").unwrap_or(\"new\")\n    Ok(Response.new(Seen(session: session)).set_cookie(\"session\", \"abc123\").set_cookie_with(\"theme\", \"dark\", 3600, \"/app\", False, True, \"Strict\"))\n",
    )
    .unwrap();
    let port = free_port();
    let child = Command::new(TELVAX)
        .arg("serve")
        .arg(&src)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    wait_for(port);
    let first = raw_get_with(port, "/visit", "");
    assert!(first.contains("\"session\":\"new\""), "{first}");
    assert!(
        first.contains("set-cookie: session=abc123; path=/; httponly; samesite=lax"),
        "{first}"
    );
    assert!(
        first.contains("set-cookie: theme=dark; path=/app; max-age=3600; secure; samesite=strict"),
        "{first}"
    );
    let again = raw_get_with(port, "/visit", "Cookie: theme=dark; session=\"abc123\"\r\n");
    assert!(again.contains("\"session\":\"abc123\""), "{again}");
}
