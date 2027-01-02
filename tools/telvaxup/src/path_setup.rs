//! First-run PATH integration, in the style of `scripts/install.sh`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::paths::Home;

#[derive(Debug, Clone)]
pub struct PathContext {
    pub shims_dir: PathBuf,
    pub user_home: PathBuf,
    /// Marker in `$TELVAXUP_HOME`, so PATH is only offered/configured once.
    pub marker: PathBuf,
    pub shell: String,
    pub zdotdir: Option<PathBuf>,
    pub xdg_config_home: Option<PathBuf>,
    pub path_env: String,
    pub no_modify_path: bool,
}

impl PathContext {
    pub fn from_env(home: &Home) -> Self {
        let user_home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(|| home.root().to_path_buf());
        let no_modify_path =
            env_flag("TELVAXUP_NO_MODIFY_PATH") || env_flag("TELVAX_NO_MODIFY_PATH");
        Self {
            shims_dir: home.shims_dir(),
            user_home,
            marker: home.path_marker_file(),
            shell: std::env::var("SHELL").unwrap_or_default(),
            zdotdir: std::env::var_os("ZDOTDIR").map(PathBuf::from),
            xdg_config_home: std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from),
            path_env: std::env::var("PATH").unwrap_or_default(),
            no_modify_path,
        }
    }

    /// Shell startup file to edit (Unix) and the exact line appended to it.
    pub fn startup_file_and_line(&self) -> (PathBuf, String) {
        let shims = self.shims_dir.to_string_lossy().into_owned();
        let shell = self.shell.trim_end_matches('/');
        let base = shell.rsplit('/').next().unwrap_or("");
        match base {
            "zsh" => (
                self.zdotdir
                    .clone()
                    .unwrap_or_else(|| self.user_home.clone())
                    .join(".zshrc"),
                format!("export PATH=\"{shims}:$PATH\""),
            ),
            "bash" => {
                #[cfg(target_os = "macos")]
                let rc = self.user_home.join(".bash_profile");
                #[cfg(not(target_os = "macos"))]
                let rc = self.user_home.join(".bashrc");
                (rc, format!("export PATH=\"{shims}:$PATH\""))
            }
            "fish" => (
                self.xdg_config_home
                    .clone()
                    .unwrap_or_else(|| self.user_home.join(".config"))
                    .join("fish/conf.d/telvax.fish"),
                format!("set -gx PATH \"{shims}\" $PATH"),
            ),
            _ => (
                self.user_home.join(".profile"),
                format!("export PATH=\"{shims}:$PATH\""),
            ),
        }
    }

    pub fn path_contains_shims(&self) -> bool {
        let sep = if cfg!(windows) { ';' } else { ':' };
        self.path_env
            .split(sep)
            .any(|entry| Path::new(entry) == self.shims_dir)
    }

    /// Returns a message to display on first setup, or `None` if nothing to do.
    pub fn ensure(&self) -> Result<Option<String>, String> {
        if self.marker.exists() || self.path_contains_shims() {
            let _ = self.mark_configured();
            return Ok(None);
        }
        #[cfg_attr(windows, allow(unused_variables))]
        let (rc, line) = self.startup_file_and_line();
        if self.no_modify_path {
            let _ = self.mark_configured();
            return Ok(Some(format!(
                "add {shims} to PATH:  {line}",
                shims = self.shims_dir.display()
            )));
        }
        #[cfg(windows)]
        {
            let msg = self.add_to_windows_user_path()?;
            let _ = self.mark_configured();
            return Ok(Some(msg));
        }
        #[cfg(not(windows))]
        {
            if rc_already_configures(&rc, &line, &self.shims_dir) {
                let _ = self.mark_configured();
                return Ok(None);
            }
            let parent = rc.parent().unwrap_or_else(|| Path::new("."));
            let write = fs::create_dir_all(parent).and_then(|()| {
                use std::io::Write;
                let mut f = fs::OpenOptions::new().create(true).append(true).open(&rc)?;
                writeln!(f, "\n{line} # added by the telvax installer")
            });
            match write {
                Ok(()) => {
                    let _ = self.mark_configured();
                    Ok(Some(format!(
                        "added {} to PATH in {}\nopen a new terminal, or run now:  {line}",
                        self.shims_dir.display(),
                        rc.display()
                    )))
                }
                Err(e) => Ok(Some(format!(
                    "could not write {} ({e}); add this line to your shell's startup file:  {line}",
                    rc.display()
                ))),
            }
        }
    }

    fn mark_configured(&self) -> Result<(), String> {
        let parent = self.marker.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        fs::write(&self.marker, "1\n")
            .map_err(|e| format!("cannot write {}: {e}", self.marker.display()))
    }

    #[cfg(windows)]
    fn add_to_windows_user_path(&self) -> Result<String, String> {
        use std::process::Command;
        let shims = self.shims_dir.to_string_lossy();
        let query = Command::new("reg")
            .args(["query", "HKCU\\Environment", "/v", "Path"])
            .output()
            .map_err(|e| format!("cannot read Windows user PATH: {e}"))?;
        let text = String::from_utf8_lossy(&query.stdout);
        let current = text
            .lines()
            .find(|l| l.trim_start().starts_with("Path"))
            .and_then(|l| l.split_once("REG_"))
            .map(|(_, rest)| rest.splitn(2, "  ").last().unwrap_or("").trim().to_string())
            .unwrap_or_default();
        if current.split(';').any(|p| p.eq_ignore_ascii_case(&shims)) {
            return Ok(String::new());
        }
        let new_path = if current.is_empty() {
            shims.to_string()
        } else {
            format!("{shims};{current}")
        };
        let status = Command::new("reg")
            .args([
                "add",
                "HKCU\\Environment",
                "/v",
                "Path",
                "/t",
                "REG_EXPAND_SZ",
                "/d",
                &new_path,
                "/f",
            ])
            .status()
            .map_err(|e| format!("cannot update Windows user PATH: {e}"))?;
        if !status.success() {
            return Err(format!(
                "could not update Windows user PATH; add {shims} manually"
            ));
        }
        Ok(format!(
            "added {shims} to your Windows user PATH (open a new terminal)"
        ))
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| !v.trim().is_empty() && v.trim() != "0")
        .unwrap_or(false)
}

/// True when `rc` already adds this shims directory to PATH (exact line or any
/// non-comment line mentioning both the directory and PATH).
pub fn rc_already_configures(rc: &Path, line: &str, shims_dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(rc) else {
        return false;
    };
    let dir = shims_dir.to_string_lossy();
    text.lines().any(|existing| {
        let trimmed = existing.trim();
        trimmed == line
            || (!trimmed.starts_with('#')
                && trimmed.contains("PATH")
                && trimmed.contains(dir.as_ref()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(root: &Path, shims: &Path, shell: &str) -> PathContext {
        PathContext {
            shims_dir: shims.to_path_buf(),
            user_home: root.to_path_buf(),
            marker: root.join("marker"),
            shell: shell.to_string(),
            zdotdir: None,
            xdg_config_home: None,
            path_env: "/usr/bin:/bin".to_string(),
            no_modify_path: false,
        }
    }

    #[test]
    fn startup_files_match_shell() {
        let root = Path::new("/home/user");
        let shims = Path::new("/home/user/.telvaxup/shims");
        let (zsh, line) = ctx(root, shims, "/bin/zsh").startup_file_and_line();
        assert_eq!(zsh, root.join(".zshrc"));
        assert_eq!(line, "export PATH=\"/home/user/.telvaxup/shims:$PATH\"");
        let (fish, line) = ctx(root, shims, "/usr/bin/fish").startup_file_and_line();
        assert_eq!(fish, root.join(".config/fish/conf.d/telvax.fish"));
        assert_eq!(line, "set -gx PATH \"/home/user/.telvaxup/shims\" $PATH");
        let (bash, _) = ctx(root, shims, "/bin/bash").startup_file_and_line();
        assert!(bash.ends_with(if cfg!(target_os = "macos") {
            ".bash_profile"
        } else {
            ".bashrc"
        }));
        let (other, _) = ctx(root, shims, "/bin/sh").startup_file_and_line();
        assert_eq!(other, root.join(".profile"));
    }

    #[test]
    #[cfg(not(windows))]
    fn detects_existing_path_and_avoid_duplicate_lines() {
        let dir = std::env::temp_dir().join(format!(
            "telvaxup-path-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let shims = dir.join("shims");
        let mut c = ctx(&dir, &shims, "/bin/zsh");
        let (rc, line) = c.startup_file_and_line();
        assert!(!rc_already_configures(&rc, &line, &shims));

        // No modification + first run yields a hint and marks it as done.
        c.no_modify_path = true;
        assert!(c.ensure().unwrap().unwrap().contains("add "));
        assert!(c.ensure().unwrap().is_none());
        fs::remove_file(&c.marker).unwrap();

        // PATH already contains the dir: nothing written.
        c.no_modify_path = false;
        let sep = if cfg!(windows) { ';' } else { ':' };
        c.path_env = format!("/usr/bin{sep}{}", shims.display());
        assert!(c.path_contains_shims());
        assert!(c.ensure().unwrap().is_none());
        assert!(!rc.exists());
        fs::remove_file(&c.marker).unwrap();

        // First real run writes the line once.
        c.path_env = "/usr/bin".to_string();
        let msg = c.ensure().unwrap().unwrap();
        assert!(msg.contains(&rc.display().to_string()));
        assert_eq!(fs::read_to_string(&rc).unwrap().matches(&line).count(), 1);
        assert!(rc_already_configures(&rc, &line, &shims));
        fs::remove_file(&c.marker).unwrap();
        assert!(c.ensure().unwrap().is_none()); // second run does not duplicate
        assert_eq!(fs::read_to_string(&rc).unwrap().matches(&line).count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
