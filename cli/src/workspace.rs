//! First-contact commands (`new`, `init`, `add`, `publish`) and version/environment commands
//! (`upgrade`, `env`), sharing the tools that already exist instead of duplicating them:
//! `tvpm` owns project and package operations, `telvaxup` owns installed compiler versions.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{CliError, failed};

/// Finds a companion program next to this binary first, then on `PATH`.
fn find_tool(name: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(sibling) = exe.parent().map(|p| p.join(&exe_name))
        && sibling.is_file()
    {
        return Some(sibling);
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(&exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Runs a companion program with inherited stdio and propagates its exit code.
fn exec(tool: &Path, args: &[&str]) -> Result<(), CliError> {
    let status = Command::new(tool)
        .args(args)
        .status()
        .map_err(|e| CliError::Failed(format!("cannot run `{}`: {e}", tool.display())))?;
    match status.code() {
        Some(0) => Ok(()),
        Some(code) => Err(CliError::Exit(code)),
        None => failed(format!("`{}` was terminated by a signal", tool.display())),
    }
}

fn tvpm() -> Result<PathBuf, CliError> {
    find_tool("tvpm").ok_or_else(|| {
        CliError::Failed(
            "`tvpm` was not found next to `telvax` or on PATH; reinstall with the official installer \
             (see https://github.com/telvax/telvax#installing)"
                .into(),
        )
    })
}

fn telvaxup() -> Result<PathBuf, CliError> {
    find_tool("telvaxup").ok_or_else(|| {
        CliError::Failed(
            "`telvaxup` is not installed; install the version manager with \
             `curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/install-telvaxup.sh | sh` \
             (or `irm .../install-telvaxup.ps1 | iex` on Windows)".into(),
        )
    })
}

/// Prepends the subcommand to the remaining arguments without allocating twice.
fn with_first<'a>(first: &'a str, rest: &[&'a str]) -> Vec<&'a str> {
    let mut v = Vec::with_capacity(rest.len() + 1);
    v.push(first);
    v.extend_from_slice(rest);
    v
}

pub fn run(args: &[&str]) -> Result<(), CliError> {
    match args {
        ["new", rest @ ..] => exec(&tvpm()?, &with_first("new", rest)),
        ["init", rest @ ..] => exec(&tvpm()?, &with_first("init", rest)),
        ["add", rest @ ..] => exec(&tvpm()?, &with_first("add", rest)),
        ["publish", rest @ ..] => exec(&tvpm()?, &with_first("publish", rest)),
        // `upgrade` delegates to `telvaxup` when available (version manager), otherwise to
        // `self update` (the installer's own folder).
        ["upgrade", rest @ ..] => upgrade(rest),
        // `env` is the short form of `telvaxup` for day-to-day version switching.
        ["env", rest @ ..] => env(rest),
        _ => Err(CliError::Usage),
    }
}

fn upgrade(rest: &[&str]) -> Result<(), CliError> {
    if let Ok(up) = telvaxup() {
        let mut args = vec!["install"];
        args.extend_from_slice(rest);
        return exec(&up, &args);
    }
    crate::selfcmd::run(&{
        let mut v = vec!["update"];
        v.extend_from_slice(rest);
        v
    })
}

fn env(rest: &[&str]) -> Result<(), CliError> {
    let up = telvaxup()?;
    match rest {
        [] => exec(&up, &["list"]),
        // `telvax env use 1.0.5` means `telvaxup use 1.0.5`.
        ["use", ..]
        | ["install", ..]
        | ["uninstall", ..]
        | ["list", ..]
        | ["active", ..]
        | ["current", ..] => exec(&up, rest),
        [word, ..] if !word.starts_with('-') => failed(format!(
            "unknown `telvax env {word}`; expected `list`, `use`, `install`, `uninstall` or `active`"
        )),
        _ => Err(CliError::Usage),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_tool_uses_path() {
        // `sh` exists on every Unix system, and `cmd` on Windows.
        let name = if cfg!(windows) { "cmd" } else { "sh" };
        assert!(find_tool(name).is_some());
        assert!(find_tool("telvax-definitely-not-a-tool-12345").is_none());
    }
}
