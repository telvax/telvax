//! POSIX-only end-to-end tests (shell shims and #!/bin/sh fixtures); Windows shims are .cmd/.bat.
#![cfg(not(windows))]

//! End-to-end tests for `telvaxup` against local `file://` and HTTP mirrors.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use flate2::write::GzEncoder;
use telvaxup::checksum::sha256_hex;
use telvaxup::fetch::release_url;
use telvaxup::target;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_telvaxup"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "telvaxup-it-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn host_target() -> &'static str {
    target::target_for(std::env::consts::OS, std::env::consts::ARCH).unwrap()
}

fn run(home: &Path, base: &str, args: &[&str]) -> Output {
    let mut cmd = Command::new(bin());
    cmd.args(args)
        .env("TELVAXUP_HOME", home)
        .env("TELVAX_DOWNLOAD_BASE", base)
        .env("TELVAXUP_TARGET", host_target())
        .env("TELVAXUP_NO_MODIFY_PATH", "1")
        .env("HOME", home)
        .env_remove("TELVAXUP_LITE")
        .env_remove("TELVAX_LITE");
    cmd.output().unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Builds a tiny release archive (`.tar.gz` or `.zip`) with dummy `telvax` and
/// `tvpm` scripts, plus its `.sha256` file, under `base/download/v<version>/`.
fn add_release(
    base: &Path,
    version: &str,
    asset: &str,
    target: &str,
    bad_checksum: bool,
) -> String {
    let ext = target::archive_ext(target);
    let dir = base.join("download").join(format!("v{version}"));
    fs::create_dir_all(&dir).unwrap();
    let file_name = format!("{asset}-{target}.{ext}");
    let suffix = target::exe_suffix(target);
    let archive = make_archive(
        ext,
        &[
            (
                "telvax",
                format!("#!/bin/sh\necho \"telvax {version}\"\n").into_bytes(),
            ),
            (
                "tvpm",
                format!("#!/bin/sh\necho \"tvpm {version}\"\n").into_bytes(),
            ),
        ],
        suffix,
    );
    let digest = if bad_checksum {
        "0".repeat(64)
    } else {
        sha256_hex(&archive)
    };
    fs::write(dir.join(&file_name), &archive).unwrap();
    fs::write(
        dir.join(format!("{file_name}.sha256")),
        format!("{digest}  {file_name}\n"),
    )
    .unwrap();
    release_url(
        &format!("file://{}", base.display()),
        version,
        asset,
        target,
        ext,
    )
}

fn make_archive(ext: &str, files: &[(&str, Vec<u8>)], suffix: &str) -> Vec<u8> {
    let named: Vec<(String, Vec<u8>)> = files
        .iter()
        .map(|(name, data)| (format!("{name}{suffix}"), data.clone()))
        .collect();
    if ext == "zip" {
        return make_zip(&named);
    }
    let mut tar_bytes = Vec::new();
    {
        let mut builder = tar::Builder::new(&mut tar_bytes);
        for (name, data) in &named {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(&mut header, format!("bin/{name}"), &data[..])
                .unwrap();
        }
        builder.finish().unwrap();
    }
    let mut gz = GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(&tar_bytes).unwrap();
    gz.finish().unwrap()
}

/// Minimal stored-only ZIP writer (enough for test release assets).
fn make_zip(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut entries = Vec::new();
    for (name, data) in files {
        let offset = out.len() as u32;
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        entries.push((name.as_str(), data.len(), offset));
    }
    let cd_offset = out.len() as u32;
    for (name, len, offset) in &entries {
        out.extend_from_slice(b"PK\x01\x02");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(*len as u32).to_le_bytes());
        out.extend_from_slice(&(*len as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    let cd_size = out.len() as u32 - cd_offset;
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

struct HttpMirror {
    base: String,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl HttpMirror {
    fn start(root: PathBuf) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let server_root = root.clone();
        let handle = thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut buf = [0u8; 4096];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let path = req
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("/")
                            .trim_start_matches('/');
                        let file = server_root.join(path);
                        let body = if file.is_file() && file.starts_with(&server_root) {
                            fs::read(&file).unwrap_or_default()
                        } else {
                            Vec::new()
                        };
                        let status = if body.is_empty() {
                            "404 Not Found"
                        } else {
                            "200 OK"
                        };
                        let head = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        if !body.is_empty() {
                            let _ = stream.write_all(&body);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            base: format!("http://{addr}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for HttpMirror {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn help_and_version_work_without_any_installation() {
    let home = temp_dir("help");
    let out = run(&home, "file:///nonexistent", &["--help"]);
    assert!(out.status.success());
    assert!(stdout(&out).contains("telvaxup install <version>"));
    let out = run(&home, "file:///nonexistent", &["--version"]);
    assert!(out.status.success());
    assert_eq!(
        stdout(&out).trim(),
        format!("telvaxup {}", env!("CARGO_PKG_VERSION"))
    );
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn shims_subcommand_is_idempotent_and_needs_no_version() {
    let home = temp_dir("shims");
    let out = run(&home, "file:///nonexistent", &["shims"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains(&home.join("shims").display().to_string()));
    let shims = ["telvax", "tvpm", "telvaxup"].map(|n| home.join("shims").join(n));
    for path in &shims {
        assert!(path.is_file(), "missing {}", path.display());
    }
    let before: Vec<Vec<u8>> = shims.iter().map(|p| fs::read(p).unwrap()).collect();
    let out = run(&home, "file:///nonexistent", &["shims"]);
    assert!(out.status.success());
    let after: Vec<Vec<u8>> = shims.iter().map(|p| fs::read(p).unwrap()).collect();
    assert_eq!(before, after, "shims command must be idempotent");
    assert!(!home.join("active").exists());
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn install_use_list_uninstall_lifecycle_over_file_mirror() {
    let root = temp_dir("file");
    let home = root.join("home");
    let releases = root.join("releases");
    let base = format!("file://{}", releases.display());
    let target = host_target();
    for v in ["1.0.5", "1.0.10", "1.1.0-rc.2"] {
        add_release(&releases, v, "telvax", target, false);
    }

    // First install activates the version and creates shims.
    let out = run(&home, &base, &["install", "1.0.5"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("1.0.5 is now active"),
        "{}",
        stdout(&out)
    );
    assert_eq!(
        fs::read_to_string(home.join("active")).unwrap().trim(),
        "1.0.5"
    );
    for tool in ["telvax", "tvpm"] {
        let bin = home.join("versions/1.0.5/bin").join(if cfg!(windows) {
            format!("{tool}.exe")
        } else {
            tool.into()
        });
        assert!(bin.is_file());
    }
    for tool in SHIM_NAMES {
        assert!(home.join("shims").join(tool).exists());
    }

    // Shims dispatch to the active version; telvaxup shim never shadows --version.
    let shim_telvax = Command::new(home.join("shims").join("telvax"))
        .env("TELVAXUP_HOME", &home)
        .arg("--version")
        .output()
        .unwrap();
    assert!(shim_telvax.status.success());
    assert_eq!(stdout(&shim_telvax).trim(), "telvax 1.0.5");
    let shim_manager = Command::new(home.join("shims").join("telvaxup"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(shim_manager.status.success());
    assert_eq!(
        stdout(&shim_manager).trim(),
        format!("telvaxup {}", env!("CARGO_PKG_VERSION"))
    );

    // Installing more versions keeps the current active version by default.
    for v in ["1.0.10", "1.1.0-rc.2"] {
        let out = run(&home, &base, &["install", v]);
        assert!(out.status.success(), "{}", stderr(&out));
    }
    assert_eq!(
        fs::read_to_string(home.join("active")).unwrap().trim(),
        "1.0.5"
    );

    let out = run(&home, &base, &["list"]);
    assert!(out.status.success());
    assert_eq!(
        stdout(&out).lines().collect::<Vec<_>>(),
        [
            "* 1.0.5       active",
            "  1.0.10      available",
            "  1.1.0-rc.2  available"
        ]
    );

    let out = run(&home, &base, &["active"]);
    assert_eq!(stdout(&out).trim(), "1.0.5");
    let out = run(&home, &base, &["current"]);
    assert!(stdout(&out).contains("telvax 1.0.5"));

    // use switches active version and refreshes shims.
    let out = run(&home, &base, &["use", "1.1.0-rc.2"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(
        fs::read_to_string(home.join("active")).unwrap().trim(),
        "1.1.0-rc.2"
    );
    let shim_telvax = Command::new(home.join("shims").join("telvax"))
        .env("TELVAXUP_HOME", &home)
        .arg("--version")
        .output()
        .unwrap();
    assert_eq!(stdout(&shim_telvax).trim(), "telvax 1.1.0-rc.2");

    // Use of a missing version fails with an install hint.
    let out = run(&home, &base, &["use", "2.0.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("telvaxup install 2.0.0"),
        "{}",
        stderr(&out)
    );

    // Uninstalling the active pre-release selects the highest remaining stable version.
    let out = run(&home, &base, &["uninstall", "1.1.0-rc.2"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("switched active version to 1.0.10"));
    assert_eq!(
        fs::read_to_string(home.join("active")).unwrap().trim(),
        "1.0.10"
    );
    assert!(!home.join("versions/1.1.0-rc.2").exists());

    let out = run(&home, &base, &["uninstall", "1.0.10"]);
    assert!(out.status.success());
    assert_eq!(
        fs::read_to_string(home.join("active")).unwrap().trim(),
        "1.0.5"
    );

    let out = run(&home, &base, &["uninstall", "1.0.5"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!home.join("active").exists());
    assert!(stderr(&out).contains("no stable version remains active"));
    assert_eq!(
        stdout(&run(&home, &base, &["list"])).trim(),
        "no versions installed"
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn checksum_mismatch_installs_nothing() {
    let root = temp_dir("badsha");
    let home = root.join("home");
    let releases = root.join("releases");
    add_release(&releases, "1.2.3", "telvax", host_target(), true);
    let out = run(
        &home,
        &format!("file://{}", releases.display()),
        &["install", "1.2.3"],
    );
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("SHA-256 mismatch"),
        "{}",
        stderr(&out)
    );
    assert!(!home.join("versions/1.2.3").exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn install_over_http_and_lite_and_flags() {
    let root = temp_dir("http");
    let home = root.join("home");
    let releases = root.join("releases");
    let target = host_target();
    add_release(&releases, "1.0.5", "telvax", target, false);
    add_release(&releases, "1.1.0", "telvax", target, false);
    add_release(&releases, "1.1.0", "telvax-lite", target, false);
    let mirror = HttpMirror::start(releases.clone());
    let base = &mirror.base;

    let out = run(&home, base, &["install", "1.0.5", "--no-use"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!home.join("active").exists());

    let mut cmd = Command::new(bin());
    cmd.args(["install", "1.1.0", "--use"])
        .env("TELVAXUP_HOME", &home)
        .env("TELVAX_DOWNLOAD_BASE", base)
        .env("TELVAXUP_TARGET", target)
        .env("TELVAXUP_NO_MODIFY_PATH", "1")
        .env("TELVAXUP_LITE", "1")
        .env("HOME", &home);
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("telvax-lite"), "{}", stdout(&out));
    assert_eq!(
        fs::read_to_string(home.join("active")).unwrap().trim(),
        "1.1.0"
    );

    // Idempotent reinstall and --force swap.
    let out = run(&home, base, &["install", "1.1.0"]);
    assert!(out.status.success());
    assert!(stdout(&out).contains("already installed"));
    let out = run(&home, base, &["install", "1.1.0", "--force"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("installed"));

    // A zip asset (Windows target) is also unpacked correctly.
    let win_target = "x86_64-pc-windows-msvc";
    add_release(&releases, "1.0.5", "telvax", win_target, false);
    let mut cmd = Command::new(bin());
    cmd.args(["install", "1.0.5", "--no-use", "--force"])
        .env("TELVAXUP_HOME", &home)
        .env("TELVAX_DOWNLOAD_BASE", base)
        .env("TELVAXUP_TARGET", win_target)
        .env("TELVAXUP_NO_MODIFY_PATH", "1")
        .env("HOME", &home);
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(home.join("versions/1.0.5/bin/telvax.exe").is_file());

    fs::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
const SHIM_NAMES: [&str; 3] = ["telvax.cmd", "tvpm.cmd", "telvaxup.cmd"];
#[cfg(not(windows))]
const SHIM_NAMES: [&str; 3] = ["telvax", "tvpm", "telvaxup"];
