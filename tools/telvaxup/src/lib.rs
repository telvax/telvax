//! `telvaxup`: a first-class version manager for `telvax` and `tvpm`.
//!
//! Versions live in `$TELVAXUP_HOME/versions/<version>/bin` (default `~/.telvaxup`),
//! with dispatch shims in `$TELVAXUP_HOME/shims` and the selected version in
//! `$TELVAXUP_HOME/active`.

pub mod archive;
pub mod checksum;
pub mod fetch;
pub mod path_setup;
pub mod paths;
pub mod shims;
pub mod target;
pub mod version;

use std::fs;
use std::path::PathBuf;

use paths::Home;
use version::ReleaseVersion;

/// Runtime configuration resolved from the environment (or constructed directly in tests).
#[derive(Debug, Clone)]
pub struct Config {
    pub home: Home,
    pub download_base: String,
    /// Fixed target (e.g. from `TELVAXUP_TARGET`); `None` means detect the host.
    pub target: Option<String>,
    pub lite: bool,
    pub no_modify_path: bool,
    /// Absolute path of the real `telvaxup` binary, embedded in its shim.
    pub self_exe: PathBuf,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let home = Home::from_env()?;
        let download_base = std::env::var("TELVAX_DOWNLOAD_BASE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| fetch::DEFAULT_DOWNLOAD_BASE.to_string());
        let target = std::env::var("TELVAXUP_TARGET")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().to_string());
        let self_exe = std::env::current_exe()
            .map_err(|e| format!("cannot locate the telvaxup executable: {e}"))?;
        Ok(Self {
            home,
            download_base,
            target,
            lite: env_flag("TELVAXUP_LITE") || env_flag("TELVAX_LITE"),
            no_modify_path: env_flag("TELVAXUP_NO_MODIFY_PATH")
                || env_flag("TELVAX_NO_MODIFY_PATH"),
            self_exe,
        })
    }

    pub fn asset_name(&self) -> &'static str {
        if self.lite { "telvax-lite" } else { "telvax" }
    }

    pub fn target(&self) -> Result<String, String> {
        match &self.target {
            Some(t) if target::is_supported_target(t) => Ok(t.clone()),
            Some(t) => Err(format!(
                "unsupported target `{t}` (supported: {})",
                target::SUPPORTED_TARGETS.join(", ")
            )),
            None => target::detect_target(),
        }
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| !v.trim().is_empty() && v.trim() != "0")
        .unwrap_or(false)
}

/// Whether `install` should make the newly installed version active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activate {
    /// Activate when no version is active yet, otherwise keep the active version.
    Default,
    /// Always activate the installed version.
    Yes,
    /// Never change the active version.
    No,
}

#[derive(Debug, Default)]
pub struct Outcome {
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

impl Outcome {
    fn message(m: impl Into<String>) -> Self {
        Self {
            messages: vec![m.into()],
            warnings: Vec::new(),
        }
    }

    fn push(&mut self, m: impl Into<String>) {
        self.messages.push(m.into());
    }
}

/// Creates or refreshes the shims without requiring an installed version.
/// Does not touch PATH (that is handled by `install`/`use`, or by an external
/// installer such as `scripts/install-telvaxup.sh`).
pub fn cmd_shims(cfg: &Config) -> Result<Outcome, String> {
    shims::write_shims(&cfg.home, &cfg.self_exe)?;
    Ok(Outcome::message(format!(
        "shims directory: {}",
        cfg.home.shims_dir().display()
    )))
}

/// Downloads, verifies, unpacks and stages a release version.
pub fn install(
    cfg: &Config,
    input: &str,
    activate: Activate,
    force: bool,
) -> Result<Outcome, String> {
    let version = ReleaseVersion::parse(input)?;
    let v = version.as_str();
    let target = cfg.target()?;
    let ext = target::archive_ext(&target);
    let asset = cfg.asset_name();
    let url = fetch::release_url(&cfg.download_base, &v, asset, &target, ext);
    let sha_url = format!("{url}.sha256");
    let versions_dir = cfg.home.versions_dir();
    let bin_dir = cfg.home.version_bin_dir(&v);
    fs::create_dir_all(&versions_dir)
        .map_err(|e| format!("cannot create {}: {e}", versions_dir.display()))?;

    let mut outcome = Outcome::default();
    if bin_dir.exists() && !force {
        outcome.push(format!("{v} is already installed"));
    } else {
        eprintln!("downloading {url}");
        let archive = fetch::get(&url)?;
        let sha_bytes = fetch::get(&sha_url)
            .map_err(|e| format!("could not download the checksum, {sha_url}: {e}"))?;
        checksum::verify(&archive, &String::from_utf8_lossy(&sha_bytes))?;

        let staged = paths::temp_path(&versions_dir, &format!("{v}.install"));
        let staged_bin = staged.join("bin");
        let result = (|| -> Result<(), String> {
            fs::create_dir_all(&staged_bin)
                .map_err(|e| format!("cannot create {}: {e}", staged_bin.display()))?;
            let extracted = if ext == "zip" {
                archive::extract_zip(&archive, &staged_bin)?
            } else {
                archive::extract_tar_gz(&archive, &staged_bin)?
            };
            let suffix = target::exe_suffix(&target);
            for tool in ["telvax", "tvpm"] {
                let wanted = format!("{tool}{suffix}");
                if !extracted.iter().any(|n| n == &wanted) {
                    return Err(format!("archive {url} does not contain {wanted}"));
                }
            }
            for name in &extracted {
                paths::set_executable(&staged_bin.join(name))?;
            }

            let dest = cfg.home.version_dir(&v);
            let backup = if dest.exists() {
                let old = paths::temp_path(&versions_dir, &format!("{v}.old"));
                // A directory rename never overwrites a running binary in place; on Windows
                // this fails cleanly if the old executable is still in use.
                fs::rename(&dest, &old).map_err(|e| {
                    format!(
                        "cannot replace {}: {e}; stop any running {} process first",
                        dest.display(),
                        v
                    )
                })?;
                Some(old)
            } else {
                None
            };
            if let Err(e) = fs::rename(&staged, &dest) {
                if let Some(old) = backup {
                    let _ = fs::rename(&old, &dest);
                }
                return Err(format!("cannot install {v}: {e}"));
            }
            if let Some(old) = backup {
                let _ = fs::remove_dir_all(&old);
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&staged);
        }
        result?;
        outcome.push(format!(
            "installed {asset} {v} ({target}) to {}",
            bin_dir.display()
        ));
    }

    shims::write_shims(&cfg.home, &cfg.self_exe)?;
    let should_activate = match activate {
        Activate::Yes => true,
        Activate::No => false,
        Activate::Default => cfg.home.active()?.is_none(),
    };
    if should_activate {
        cfg.home.set_active(Some(&version))?;
        outcome.push(format!("{v} is now active"));
    } else {
        let current = cfg.home.active()?;
        if current.as_ref() != Some(&version) {
            outcome.push(format!("run `telvaxup use {v}` to make it active"));
        }
    }
    if let Some(msg) = path_setup::PathContext::from_env(&cfg.home).ensure()? {
        outcome.push(msg);
    }
    Ok(outcome)
}

/// Selects an installed version, writes `active` and refreshes shims.
pub fn use_version(cfg: &Config, input: &str) -> Result<Outcome, String> {
    let version = ReleaseVersion::parse(input)?;
    let v = version.as_str();
    if !cfg.home.is_installed(&version) {
        return Err(format!(
            "version {v} is not installed; run `telvaxup install {v}`"
        ));
    }
    cfg.home.set_active(Some(&version))?;
    shims::write_shims(&cfg.home, &cfg.self_exe)?;
    let mut outcome = Outcome::message(format!("{v} is now active"));
    if let Some(msg) = path_setup::PathContext::from_env(&cfg.home).ensure()? {
        outcome.push(msg);
    }
    Ok(outcome)
}

/// Installed versions in ascending SemVer order, marking the active one.
pub fn list(cfg: &Config) -> Result<Outcome, String> {
    let versions = cfg.home.installed_versions()?;
    let active = cfg.home.active()?;
    if versions.is_empty() {
        return Ok(Outcome::message("no versions installed"));
    }
    let width = versions.iter().map(|v| v.as_str().len()).max().unwrap_or(0);
    let mut outcome = Outcome::default();
    for v in versions {
        let is_active = active.as_ref() == Some(&v);
        let marker = if is_active { "*" } else { " " };
        let status = if is_active { "active" } else { "available" };
        outcome.push(format!("{marker} {:width$}  {status}", v.as_str()));
    }
    Ok(outcome)
}

/// Prints the active version alone (script-friendly).
pub fn active(cfg: &Config) -> Result<Outcome, String> {
    let v = cfg
        .home
        .active()?
        .ok_or_else(|| "no active version; run `telvaxup use <version>`".to_string())?;
    Ok(Outcome::message(v.as_str()))
}

/// Prints the active version with a little context.
pub fn current(cfg: &Config) -> Result<Outcome, String> {
    let v = cfg
        .home
        .active()?
        .ok_or_else(|| "no active version; run `telvaxup use <version>`".to_string())?;
    let mut outcome = Outcome::message(format!(
        "telvax {} ({})",
        v.as_str(),
        cfg.home.version_bin_dir(&v.as_str()).display()
    ));
    if !cfg.home.is_installed(&v) {
        outcome.warnings.push(format!(
            "version {v} is not installed; run `telvaxup install {v}`"
        ));
    }
    Ok(outcome)
}

/// Removes an installed version and, if it was active, selects the highest
/// remaining stable version (or clears active with a warning).
pub fn uninstall(cfg: &Config, input: &str) -> Result<Outcome, String> {
    let version = ReleaseVersion::parse(input)?;
    let v = version.as_str();
    let dir = cfg.home.version_dir(&v);
    if !dir.exists() {
        return Err(format!("version {v} is not installed; run `telvaxup list`"));
    }
    let active = cfg.home.active()?;
    let versions_dir = cfg.home.versions_dir();
    let trash = paths::temp_path(&versions_dir, &format!("{v}.remove"));
    fs::rename(&dir, &trash).map_err(|e| {
        format!(
            "cannot remove {}: {e}; if a binary from {v} is running, stop it first",
            dir.display()
        )
    })?;
    fs::remove_dir_all(&trash).map_err(|e| format!("cannot remove {}: {e}", trash.display()))?;

    let mut outcome = Outcome::message(format!("uninstalled {v}"));
    if active.as_ref() == Some(&version) {
        let remaining: Vec<ReleaseVersion> = cfg
            .home
            .installed_versions()?
            .into_iter()
            .filter(|r| r != &version)
            .collect();
        let next = version::highest_stable(&remaining);
        cfg.home.set_active(next.as_ref())?;
        match next {
            Some(next) => outcome.push(format!("switched active version to {next}")),
            None => outcome.warnings.push(
                "no stable version remains active; run `telvaxup use <version>` or install one"
                    .to_string(),
            ),
        }
    }
    shims::write_shims(&cfg.home, &cfg.self_exe)?;
    Ok(outcome)
}

/// Replaces the running `telvaxup` binary with the `telvaxup-<target>` release asset.
pub fn self_update(cfg: &Config, version: Option<&str>) -> Result<Outcome, String> {
    let target = cfg.target()?;
    let ext = target::archive_ext(&target);
    let url = match version {
        Some(input) => {
            let v = ReleaseVersion::parse(input)?.as_str();
            fetch::release_url(&cfg.download_base, &v, "telvaxup", &target, ext)
        }
        None => format!(
            "{}/latest/download/telvaxup-{}.{}",
            cfg.download_base.trim_end_matches('/'),
            target,
            ext
        ),
    };
    let sha_url = format!("{url}.sha256");
    eprintln!("downloading {url}");
    let archive = fetch::get(&url)?;
    let sha_bytes = fetch::get(&sha_url)
        .map_err(|e| format!("could not download the checksum, {sha_url}: {e}"))?;
    checksum::verify(&archive, &String::from_utf8_lossy(&sha_bytes))?;

    let exe = &cfg.self_exe;
    let parent = exe.parent().unwrap_or_else(|| std::path::Path::new("."));
    let staged_dir = paths::temp_path(parent, ".telvaxup-self");
    let result = (|| -> Result<(), String> {
        fs::create_dir_all(&staged_dir)
            .map_err(|e| format!("cannot create {}: {e}", staged_dir.display()))?;
        if ext == "zip" {
            archive::extract_zip(&archive, &staged_dir)?;
        } else {
            archive::extract_tar_gz(&archive, &staged_dir)?;
        }
        let extracted = staged_dir.join(if ext == "zip" {
            "telvaxup.exe"
        } else {
            "telvaxup"
        });
        if !extracted.is_file() {
            return Err(format!(
                "archive {url} does not contain the telvaxup binary"
            ));
        }
        paths::set_executable(&extracted)?;
        // Rename onto the running executable replaces its inode on Unix without
        // overwriting the bytes of the running process.
        fs::rename(&extracted, exe).map_err(|e| {
            format!(
                "cannot replace {}: {e}; stop any running telvaxup process first",
                exe.display()
            )
        })?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(&staged_dir);
    result?;
    shims::write_shims(&cfg.home, exe)?;
    Ok(Outcome::message("telvaxup updated"))
}

/// Removes the shims, active selection and PATH line added by telvaxup.
pub fn self_uninstall(cfg: &Config) -> Result<Outcome, String> {
    let shims_dir = cfg.home.shims_dir();
    match fs::remove_dir_all(&shims_dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot remove {}: {e}", shims_dir.display())),
    }
    cfg.home.set_active(None)?;
    let _ = fs::remove_file(cfg.home.path_marker_file());
    let ctx = path_setup::PathContext {
        no_modify_path: true,
        ..path_setup::PathContext::from_env(&cfg.home)
    };
    let (rc, _) = ctx.startup_file_and_line();
    if let Ok(text) = fs::read_to_string(&rc) {
        let dir = shims_dir.to_string_lossy();
        let kept: Vec<&str> = text
            .lines()
            .filter(|line| {
                !(line.contains("PATH")
                    && (line.contains(dir.as_ref())
                        || line.contains("# added by the telvax installer")))
            })
            .collect();
        let mut new_text = kept.join("\n");
        if !new_text.is_empty() {
            new_text.push('\n');
        }
        if new_text != text {
            let _ = paths::atomic_write(&rc, new_text.as_bytes());
        }
    }
    Ok(Outcome::message(format!(
        "removed shims and active selection; delete {} to finish uninstalling telvaxup",
        cfg.self_exe.display()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> (Config, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "telvaxup-lib-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let cfg = Config {
            home: Home::new(root.clone()),
            download_base: fetch::DEFAULT_DOWNLOAD_BASE.to_string(),
            target: Some("x86_64-unknown-linux-gnu".to_string()),
            lite: false,
            no_modify_path: true,
            self_exe: PathBuf::from("/usr/local/bin/telvaxup"),
        };
        (cfg, root)
    }

    #[test]
    fn asset_name_reflects_lite() {
        let (mut cfg, root) = test_config();
        assert_eq!(cfg.asset_name(), "telvax");
        cfg.lite = true;
        assert_eq!(cfg.asset_name(), "telvax-lite");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn use_requires_installed_version_with_actionable_hint() {
        let (cfg, root) = test_config();
        let err = use_version(&cfg, "1.0.5").unwrap_err();
        assert!(err.contains("telvaxup install 1.0.5"), "{err}");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn list_marks_active_and_available() {
        let (cfg, root) = test_config();
        assert_eq!(list(&cfg).unwrap().messages, ["no versions installed"]);
        for v in ["1.0.5", "1.1.0-rc.2"] {
            fs::create_dir_all(cfg.home.version_bin_dir(v)).unwrap();
        }
        cfg.home
            .set_active(Some(&ReleaseVersion::parse("1.0.5").unwrap()))
            .unwrap();
        let lines = list(&cfg).unwrap().messages;
        assert_eq!(lines, ["* 1.0.5       active", "  1.1.0-rc.2  available"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cmd_shims_works_with_no_installed_version() {
        let (cfg, root) = test_config();
        let outcome = cmd_shims(&cfg).unwrap();
        assert!(outcome.messages[0].contains("shims"));
        #[cfg(windows)]
        let suffix = ".cmd";
        #[cfg(not(windows))]
        let suffix = "";
        assert!(
            cfg.home
                .shims_dir()
                .join(format!("telvax{suffix}"))
                .is_file()
        );
        assert!(cfg.home.shims_dir().join(format!("tvpm{suffix}")).is_file());
        assert!(
            cfg.home
                .shims_dir()
                .join(format!("telvaxup{suffix}"))
                .is_file()
        );
        fs::remove_dir_all(root).unwrap();
    }
}
