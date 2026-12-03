//! A load generator for the benchmarks of the ports (#408): `connections` keep-alive connections send the same request
//! for `duration` seconds after `warmup` seconds, and the result is one JSON line with the requests per second, the
//! latency percentiles and the answers that were not 2xx. The same client times the Python and the Telvax service, so
//! its own cost is the same on both sides.
//!
//!     cargo run --release -p telvax_bench --bin http_load -- --port 8000 --path /predict \
//!         --body '{"features": [1711000000, 0, 100, 3]}' --connections 8 --duration 10 --warmup 3

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

struct Options {
    host: String,
    port: u16,
    method: String,
    path: String,
    body: String,
    connections: usize,
    duration: f64,
    warmup: f64,
}

fn options() -> Options {
    let mut o = Options {
        host: "127.0.0.1".into(),
        port: 8000,
        method: String::new(),
        path: "/".into(),
        body: String::new(),
        connections: 8,
        duration: 10.0,
        warmup: 3.0,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--host" => o.host = value,
            "--port" => o.port = value.parse().expect("--port"),
            "--method" => o.method = value,
            "--path" => o.path = value,
            "--body" => o.body = value,
            "--connections" => o.connections = value.parse().expect("--connections"),
            "--duration" => o.duration = value.parse().expect("--duration"),
            "--warmup" => o.warmup = value.parse().expect("--warmup"),
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    if o.method.is_empty() {
        o.method = if o.body.is_empty() { "GET" } else { "POST" }.into();
    }
    o
}

/// One request on a keep-alive connection; gives the status, reading a `content-length` or a chunked body.
fn call(s: &mut TcpStream, request: &[u8]) -> std::io::Result<u16> {
    s.write_all(request)?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 16384];
    let head_end = loop {
        let n = s.read(&mut chunk)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_lowercase();
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let length = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse::<usize>().ok());
    match length {
        Some(len) => {
            while buf.len() < head_end + len {
                let n = s.read(&mut chunk)?;
                if n == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                buf.extend_from_slice(&chunk[..n]);
            }
        }
        // Chunked: read until the last chunk (`0\r\n\r\n`).
        None => {
            while !buf[head_end..].windows(5).any(|w| w == b"0\r\n\r\n") {
                let n = s.read(&mut chunk)?;
                if n == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                buf.extend_from_slice(&chunk[..n]);
            }
        }
    }
    Ok(status)
}

fn connect(o: &Options) -> TcpStream {
    let s = TcpStream::connect((o.host.as_str(), o.port)).expect("connect");
    s.set_nodelay(true).ok();
    s.set_read_timeout(Some(Duration::from_secs(30))).ok();
    s
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

fn main() {
    let o = options();
    let mut request = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\n",
        o.method, o.path, o.host
    );
    if !o.body.is_empty() {
        request.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            o.body.len()
        ));
    }
    request.push_str("\r\n");
    request.push_str(&o.body);
    let request = request.into_bytes();
    let start = Instant::now();
    let warmup = Duration::from_secs_f64(o.warmup);
    let end = warmup + Duration::from_secs_f64(o.duration);
    let results: Vec<(Vec<f64>, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..o.connections)
            .map(|_| {
                let (o, request) = (&o, &request);
                scope.spawn(move || {
                    let mut s = connect(o);
                    let (mut ms, mut bad) = (Vec::new(), 0usize);
                    loop {
                        let t = Instant::now();
                        if t.duration_since(start) >= end {
                            break;
                        }
                        let status = match call(&mut s, request) {
                            Ok(status) => status,
                            Err(_) => {
                                s = connect(o);
                                0
                            }
                        };
                        if t.duration_since(start) >= warmup {
                            ms.push(t.elapsed().as_secs_f64() * 1000.0);
                            if !(200..300).contains(&status) {
                                bad += 1;
                            }
                        }
                    }
                    (ms, bad)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread"))
            .collect()
    });
    let mut all: Vec<f64> = results
        .iter()
        .flat_map(|(ms, _)| ms.iter().copied())
        .collect();
    let bad: usize = results.iter().map(|(_, b)| b).sum();
    all.sort_by(f64::total_cmp);
    println!(
        "{{\"requests\": {}, \"rps\": {:.1}, \"p50_ms\": {:.3}, \"p99_ms\": {:.3}, \"max_ms\": {:.3}, \"not_2xx\": {}, \"connections\": {}}}",
        all.len(),
        all.len() as f64 / o.duration,
        percentile(&all, 0.5),
        percentile(&all, 0.99),
        all.last().copied().unwrap_or(0.0),
        bad,
        o.connections
    );
}
