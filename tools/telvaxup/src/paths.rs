//! Layout of `$TELVAXUP_HOME` (default `~/.telvaxup`) and atomic file helpers.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::version::ReleaseVersion;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct Home {
    root: PathBuf,
}

impl Home {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn from_env() -> Result<Self, String> {
        if let Ok(value) = std::env::var("TELVAXUP_HOME")
            && !value.trim().is_empty()
        {
            return Ok(Self::new(PathBuf::from(value)));
        }
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .ok_or_else(|| "cannot determine the home directory; set TELVAXUP_HOME".to_string())?;
        Ok(Self::new(PathBuf::from(home).join(".telvaxup")))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn versions_dir(&self) -> PathBuf {
        self.root.join("versions")
    }

    pub fn version_dir(&self, version: &str) -> PathBuf {
        self.versions_dir().join(version)
    }

    pub fn version_bin_dir(&self, version: &str) -> PathBuf {
        self.version_dir(version).join("bin")
    }

    pub fn shims_dir(&self) -> PathBuf {
        self.root.join("shims")
    }

    pub fn active_file(&self) -> PathBuf {
        self.root.join("active")
    }

    pub fn path_marker_file(&self) -> PathBuf {
        self.root.join(".path-configured")
    }

    /// Installed versions in ascending SemVer order. Unparseable or temporary
    /// directories are ignored.
    pub fn installed_versions(&self) -> Result<Vec<ReleaseVersion>, String> {
        let dir = self.versions_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", dir.display())),
        };
        let mut versions = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
            if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Ok(version) = ReleaseVersion::parse(&name) {
                versions.push(version);
            }
        }
        crate::version::sort_versions(&mut versions);
        Ok(versions)
    }

    pub fn is_installed(&self, version: &ReleaseVersion) -> bool {
        let bin = self.version_bin_dir(&version.as_str());
        let exe = crate::target::exe_suffix(&current_exe_target());
        ["telvax", "tvpm"]
            .iter()
            .all(|name| bin.join(format!("{name}{exe}")).is_file())
    }

    /// Active version, or `None` when no active file exists. A corrupt file is an error.
    pub fn active(&self) -> Result<Option<ReleaseVersion>, String> {
        let path = self.active_file();
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        ReleaseVersion::parse(trimmed).map(Some).map_err(|e| {
            format!(
                "invalid active version in {} ({e}); run `telvaxup use <version>`",
                path.display()
            )
        })
    }

    /// Atomically sets or clears the active version.
    pub fn set_active(&self, version: Option<&ReleaseVersion>) -> Result<(), String> {
        fs::create_dir_all(self.root())
            .map_err(|e| format!("cannot create {}: {e}", self.root().display()))?;
        match version {
            Some(v) => atomic_write(&self.active_file(), format!("{}\n", v.as_str()).as_bytes()),
            None => match fs::remove_file(self.active_file()) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(format!(
                    "cannot remove {}: {e}",
                    self.active_file().display()
                )),
            },
        }
    }
}

/// Target suffix appropriate for the binaries we look for in this installation.
fn current_exe_target() -> String {
    if cfg!(windows) {
        "x86_64-pc-windows-msvc".to_string()
    } else {
        "x86_64-unknown-linux-gnu".to_string()
    }
}

/// A unique temporary path in `dir`, suitable for `rename` onto `dest`.
pub fn temp_path(dir: &Path, prefix: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    dir.join(format!(".{prefix}-{}-{nanos}-{n}", std::process::id()))
}

/// Writes `contents` to a temporary sibling and renames it over `dest`.
pub fn atomic_write(dest: &Path, contents: &[u8]) -> Result<(), String> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    let tmp = temp_path(parent, ".telvaxup-tmp");
    let result = (|| -> Result<(), String> {
        fs::write(&tmp, contents).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        // Windows cannot rename over an existing file.
        if cfg!(windows) && dest.exists() {
            fs::remove_file(dest).map_err(|e| format!("cannot replace {}: {e}", dest.display()))?;
        }
        fs::rename(&tmp, dest)
            .map_err(|e| format!("cannot move {} to {}: {e}", tmp.display(), dest.display()))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[cfg(unix)]
pub fn set_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let perms = fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .permissions();
    let mode = perms.mode() | 0o111;
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
        .map_err(|e| format!("cannot make {} executable: {e}", path.display()))
}

#[cfg(not(unix))]
pub fn set_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(name: &str) -> (Home, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "telvaxup-paths-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        (Home::new(root.clone()), root)
    }

    #[test]
    fn active_file_roundtrip_and_clear() {
        let (home, root) = temp_home("active");
        assert_eq!(home.active().unwrap(), None);
        let v = ReleaseVersion::parse("1.0.5").unwrap();
        home.set_active(Some(&v)).unwrap();
        assert_eq!(fs::read_to_string(root.join("active")).unwrap(), "1.0.5\n");
        assert_eq!(home.active().unwrap(), Some(v));
        home.set_active(None).unwrap();
        assert_eq!(home.active().unwrap(), None);
        home.set_active(None).unwrap(); // idempotent
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn active_file_rejects_corrupt_content() {
        let (home, root) = temp_home("corrupt");
        fs::create_dir_all(home.root()).unwrap();
        fs::write(home.active_file(), "../escape\n").unwrap();
        assert!(
            home.active()
                .unwrap_err()
                .contains("invalid active version")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn installed_versions_sorted_and_temp_dirs_ignored() {
        let (home, root) = temp_home("list");
        let versions = home.installed_versions().unwrap();
        assert!(versions.is_empty());
        for name in ["1.0.5", "1.1.0-rc.2", "1.0.10", ".1.0.5.tmp-1", "garbage"] {
            fs::create_dir_all(home.versions_dir().join(name)).unwrap();
        }
        let got: Vec<String> = home
            .installed_versions()
            .unwrap()
            .iter()
            .map(ReleaseVersion::as_str)
            .collect();
        assert_eq!(got, ["1.0.5", "1.0.10", "1.1.0-rc.2"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn atomic_write_replaces_existing_file() {
        let (_, root) = temp_home("atomic");
        let dest = root.join("file");
        atomic_write(&dest, b"first").unwrap();
        atomic_write(&dest, b"second\n").unwrap();
        assert_eq!(fs::read_to_string(&dest).unwrap(), "second\n");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }
}
