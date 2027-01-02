//! The first-contact and version commands delegate to `tvpm` and `telvaxup` without duplicating them.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn output_retry(cmd: &mut Command) -> std::io::Result<std::process::Output> {
    for i in 0..20 {
        match cmd.output() {
            Err(e) if e.raw_os_error() == Some(26) => {
                std::thread::sleep(std::time::Duration::from_millis(50 * (i + 1)));
            }
            other => return other,
        }
    }
    cmd.output()
}

fn sandbox(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("workspace-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("bin")).unwrap();
    fs::copy(env!("CARGO_BIN_EXE_telvax"), dir.join("bin/telvax")).unwrap();
    dir
}

fn fake_tool(dir: &Path, name: &str, body: &str) {
    let file = dir.join("bin").join(name);
    fs::write(&file, format!("#!/bin/sh\n{body}\n")).unwrap();
    let mut mode = fs::metadata(&file).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    mode.set_mode(0o755);
    fs::set_permissions(&file, mode).unwrap();
}

fn run(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let mut cmd = Command::new(dir.join("bin/telvax"));
    cmd.args(args).env("PATH", dir.join("bin"));
    let out = output_retry(&mut cmd).unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn new_init_add_publish_delegate_to_tvpm() {
    let dir = sandbox("tvpm");
    fake_tool(
        &dir,
        "tvpm",
        "printf '%s\\n' \"$*\" > \"$TELVAX_LOG\"; exit ${TELVAX_RC:-0}",
    );
    let log = dir.join("log");
    for (args, expected) in [
        (
            vec!["new", "app", "--template", "job"],
            "new app --template job",
        ),
        (vec!["init"], "init"),
        (vec!["add", "pandas-compat"], "add pandas-compat"),
        (
            vec!["publish", "--registry", "/tmp/reg"],
            "publish --registry /tmp/reg",
        ),
    ] {
        let mut cmd = Command::new(dir.join("bin/telvax"));
        cmd.args(&args)
            .env("PATH", dir.join("bin"))
            .env("TELVAX_LOG", &log);
        let out = output_retry(&mut cmd).unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(fs::read_to_string(&log).unwrap().trim(), expected);
    }
    let mut cmd = Command::new(dir.join("bin/telvax"));
    cmd.args(["new", "app"])
        .env("PATH", dir.join("bin"))
        .env("TELVAX_LOG", &log)
        .env("TELVAX_RC", "7");
    let out = output_retry(&mut cmd).unwrap();
    assert_eq!(out.status.code(), Some(7));
}

#[test]
fn upgrade_and_env_delegate_to_telvaxup_or_self() {
    let dir = sandbox("up");
    fake_tool(
        &dir,
        "telvaxup",
        "printf '%s\\n' \"$*\" > \"$TELVAX_LOG\"; exit 0",
    );
    let log = dir.join("log");
    for (args, expected) in [
        (vec!["upgrade"], "install"),
        (vec!["upgrade", "1.1.0-rc.2"], "install 1.1.0-rc.2"),
        (vec!["env"], "list"),
        (vec!["env", "use", "1.0.5"], "use 1.0.5"),
        (vec!["env", "install", "1.0.5"], "install 1.0.5"),
        (vec!["env", "uninstall", "1.0.5"], "uninstall 1.0.5"),
        (vec!["env", "active"], "active"),
    ] {
        let mut cmd = Command::new(dir.join("bin/telvax"));
        cmd.args(&args)
            .env("PATH", dir.join("bin"))
            .env("TELVAX_LOG", &log);
        let out = output_retry(&mut cmd).unwrap();
        assert!(out.status.success(), "{args:?}");
        assert_eq!(fs::read_to_string(&log).unwrap().trim(), expected);
    }
    // Without telvaxup, `upgrade` falls back to `telvax self update` (requires the install marker).
    fs::remove_file(dir.join("bin/telvaxup")).unwrap();
    let (ok, _, err) = run(&dir, &["upgrade", "1.0.5"]);
    assert!(!ok);
    assert!(err.contains("not installed by the install script"), "{err}");
    let (ok, _, err) = run(&dir, &["env", "list"]);
    assert!(!ok);
    assert!(err.contains("telvaxup"), "{err}");
}

#[test]
fn doctor_shows_the_environment_diagnostics() {
    let dir = sandbox("doctor");
    fake_tool(&dir, "tvpm", "echo 'tvpm 1.0.5'");
    fake_tool(&dir, "telvaxup", "echo 'telvaxup 0.1.0'");
    let (ok, out, err) = run(&dir, &["doctor"]);
    assert!(ok, "{err}");
    assert!(
        out.starts_with("Telvax Environment Diagnostics\n\n"),
        "{out}"
    );
    assert!(out.contains("[OK] Package Manager 1.0.5\n"), "{out}");
    assert!(out.contains("[OK] Version Manager 0.1.0\n"), "{out}");
    assert!(out.contains("[OK] Architecture: "), "{out}");
    assert!(out.contains("[OK] Standard Library ("), "{out}");
    assert!(out.contains("[OK] PATH configuration\n"), "{out}");
    assert!(out.contains("\nEnvironment is ready.\n"), "{out}");
    assert!(
        out.contains("[WARN] LLVM backend unavailable\n")
            || out.contains("[OK] LLVM backend available\n")
    );
}
