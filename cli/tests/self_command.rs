//! `telvax self`: it only touches what an install script put there.
#![cfg(unix)]

use std::path::PathBuf;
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
    let dir =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    std::fs::copy(env!("CARGO_BIN_EXE_telvax"), dir.join("bin/telvax")).unwrap();
    dir
}

#[test]
fn a_program_the_script_did_not_install_is_left_alone() {
    let home = sandbox("self-foreign");
    for args in [["self", "uninstall"], ["self", "update"]] {
        let mut cmd = Command::new(home.join("bin/telvax"));
        cmd.args(args).env("HOME", &home);
        let out = output_retry(&mut cmd).unwrap();
        assert!(!out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("not installed by the install script"), "{err}");
    }
    assert!(home.join("bin/telvax").is_file());
}

#[test]
fn uninstall_removes_the_programs_and_the_path_line() {
    let home = sandbox("self-uninstall");
    let bin = home.join("bin").canonicalize().unwrap();
    std::fs::write(bin.join(".telvax-install"), "telvax\n").unwrap();
    std::fs::write(bin.join("tvpm"), "").unwrap();
    let rc = home.join(".bashrc");
    let line = format!(
        "export PATH=\"{}:$PATH\" # added by the telvax installer\n",
        bin.display()
    );
    std::fs::write(&rc, format!("alias l=ls\n{line}")).unwrap();
    let mut cmd = Command::new(bin.join("telvax"));
    cmd.args(["self", "uninstall"])
        .env("HOME", &home)
        .env_remove("ZDOTDIR")
        .env_remove("XDG_CONFIG_HOME");
    let out = output_retry(&mut cmd).unwrap();
    assert!(out.status.success(), "{out:?}");
    assert!(!bin.exists());
    assert_eq!(std::fs::read_to_string(&rc).unwrap(), "alias l=ls\n");
}
