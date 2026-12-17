//! `telvax self update` and `telvax self uninstall`, for what the install scripts put on the machine.
//! A program installed another way (cargo, a package manager, an image) is left to that tool.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{CliError, failed};

/// The file the install scripts write beside the programs.
const MARK: &str = ".telvax-install";
/// The end of the line `install.sh` adds to a shell's startup file.
const PATH_MARK: &str = "# added by the telvax installer";
const SCRIPTS: &str = "https://raw.githubusercontent.com/telvax/telvax/main/scripts";

pub fn run(args: &[&str]) -> Result<(), CliError> {
    match args {
        ["update"] => update(None),
        ["update", version] if !version.starts_with('-') => update(Some(version)),
        ["uninstall"] => uninstall(),
        _ => Err(CliError::Usage),
    }
}

fn home() -> Option<PathBuf> {
    let name = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(name).map(PathBuf::from)
}

/// The folder of this program, if an install script put it there. The scripts of 1.0.0 and before
/// wrote no mark, so their default folder counts too.
fn installed_dir() -> Result<PathBuf, CliError> {
    let exe = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .or_else(|e| failed(format!("cannot find this program: {e}")))?;
    let dir = exe.parent().unwrap_or(Path::new("."));
    let standard = home().and_then(|h| h.join(".telvax").join("bin").canonicalize().ok());
    if dir.join(MARK).is_file() || standard.as_deref() == Some(dir) {
        return Ok(dir.to_path_buf());
    }
    failed(format!(
        "`{}` was not installed by the install script: update or remove it with the tool that installed it",
        exe.display()
    ))
}

fn update(version: Option<&str>) -> Result<(), CliError> {
    if cfg!(feature = "onnx") {
        return failed(
            "the install script has no telvax-onnx build: download it from the releases page\n\
             telvax-onnx is deprecated: install the normal telvax binary and run `tvpm install onnx-runtime`",
        );
    }
    let dir = installed_dir()?;
    let prefix = match (dir.file_name(), dir.parent()) {
        (Some(name), Some(prefix)) if name == "bin" => prefix,
        _ => return failed(format!("`{}` is not a `bin` folder", dir.display())),
    };
    let script = if cfg!(windows) {
        "install.ps1"
    } else {
        "install.sh"
    };
    let file = std::env::temp_dir().join(format!("telvax-{}-{script}", std::process::id()));
    let url = format!("{SCRIPTS}/{script}");
    // `curl` comes with macOS, Windows and nearly every Linux; the first install used it too.
    let got = Command::new("curl")
        .args(["-fsSL", url.as_str(), "-o"])
        .arg(&file)
        .status()
        .or_else(|e| failed(format!("cannot run curl: {e}")))?;
    if !got.success() {
        return failed(format!("cannot download {url}"));
    }
    let mut install = if cfg!(windows) {
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
            .arg(&file)
            .env_remove("TELVAX_VERSION");
        if let Some(v) = version {
            c.env("TELVAX_VERSION", v);
        }
        c
    } else {
        let mut c = Command::new("sh");
        c.arg(&file).args(version);
        c
    };
    // The same folder and the same build as now, and PATH stays as it is.
    install
        .env("TELVAX_HOME", prefix)
        .env("TELVAX_NO_MODIFY_PATH", "1")
        .env_remove("TELVAX_LITE");
    if !cfg!(feature = "tables") {
        install.env("TELVAX_LITE", "1");
    }
    let done = install.status();
    let _ = std::fs::remove_file(&file);
    match done {
        Ok(s) if s.success() => Ok(()),
        Ok(_) => failed(String::new()),
        Err(e) => failed(format!("cannot run the install script: {e}")),
    }
}

/// `text` without the lines the installer added for `dir`.
fn without_path_line(text: &str, dir: &str) -> Option<String> {
    let ours = |line: &str| line.trim_end().ends_with(PATH_MARK) && line.contains(dir);
    if !text.lines().any(ours) {
        return None;
    }
    Some(text.split_inclusive('\n').filter(|l| !ours(l)).collect())
}

/// The startup files `install.sh` may have written.
fn startup_files(home: &Path) -> Vec<PathBuf> {
    let dir = |name: &str, other: PathBuf| std::env::var_os(name).map_or(other, PathBuf::from);
    vec![
        dir("ZDOTDIR", home.to_path_buf()).join(".zshrc"),
        home.join(".bashrc"),
        home.join(".bash_profile"),
        home.join(".profile"),
        dir("XDG_CONFIG_HOME", home.join(".config")).join("fish/conf.d/telvax.fish"),
    ]
}

fn uninstall() -> Result<(), CliError> {
    let dir = installed_dir()?;
    if cfg!(windows) {
        return uninstall_windows(&dir);
    }
    for name in ["telvax", "tvpm", MARK] {
        let file = dir.join(name);
        match std::fs::remove_file(&file) {
            Ok(()) => println!("removed {}", file.display()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return failed(format!("cannot remove {}: {e}", file.display())),
        }
    }
    if let Some(home) = home() {
        for rc in startup_files(&home) {
            let Ok(text) = std::fs::read_to_string(&rc) else {
                continue;
            };
            if let Some(rest) = without_path_line(&text, &dir.to_string_lossy()) {
                std::fs::write(&rc, rest)
                    .or_else(|e| failed(format!("cannot write {}: {e}", rc.display())))?;
                println!("removed the PATH line from {}", rc.display());
            }
        }
    }
    // Only when empty: other files of the user stay.
    let _ = std::fs::remove_dir(&dir);
    println!("telvax is uninstalled");
    Ok(())
}

/// A running program cannot delete itself on Windows: a second process does it once this one ends.
fn uninstall_windows(dir: &Path) -> Result<(), CliError> {
    // `canonicalize` gives `\\?\C:\...`; PATH holds the plain form.
    let dir = dir.to_string_lossy();
    let dir = dir.strip_prefix(r"\\?\").unwrap_or(&dir);
    let script = format!(
        "Wait-Process -Id {} -ErrorAction SilentlyContinue; \
         $d = $env:TELVAX_UNINSTALL; \
         Remove-Item -Force -ErrorAction SilentlyContinue \"$d\\telvax.exe\", \"$d\\tvpm.exe\", \"$d\\{MARK}\"; \
         $p = [Environment]::GetEnvironmentVariable('Path', 'User') -split ';' | Where-Object {{ $_ -ne $d }}; \
         [Environment]::SetEnvironmentVariable('Path', ($p -join ';'), 'User')",
        std::process::id()
    );
    Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .env("TELVAX_UNINSTALL", dir)
        .spawn()
        .or_else(|e| failed(format!("cannot run powershell: {e}")))?;
    println!("telvax is removed from {dir} and from your PATH when this command ends");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_installers_line_is_removed() {
        let dir = "/home/a/.telvax/bin";
        let text = format!(
            "alias l=ls\nexport PATH=\"{dir}:$PATH\" {PATH_MARK}\nexport PATH=\"{dir}:$PATH\"\n"
        );
        assert_eq!(
            without_path_line(&text, dir).unwrap(),
            format!("alias l=ls\nexport PATH=\"{dir}:$PATH\"\n")
        );
        assert_eq!(without_path_line(&text, "/opt/other/bin"), None);
    }
}
