//! Creation of the `telvax`, `tvpm` and `telvaxup` shims.

use std::fs;
use std::path::{Path, PathBuf};

use crate::paths::{self, Home};

pub const SHIM_TOOLS: &[&str] = &["telvax", "tvpm", "telvaxup"];

/// POSIX sh shim that dispatches `telvax`/`tvpm` to the active version's `bin`.
/// The `telvaxup` shim forwards to the real manager binary so `--version` and
/// `self` commands always reach the manager, never a recursive shim.
pub fn posix_shim(tool: &str, manager_exe: Option<&Path>) -> String {
    if let Some(exe) = manager_exe {
        return format!(
            "#!/bin/sh\n# telvaxup shim: forward to the installed telvaxup binary\nexec {} \"$@\"\n",
            quote_sh(&exe.to_string_lossy())
        );
    }
    format!(
        "\
#!/bin/sh
# telvaxup shim for {tool}
set -eu
home=\"${{TELVAXUP_HOME:-$HOME/.telvaxup}}\"
active=\"$home/active\"
if [ ! -f \"$active\" ]; then
  echo \"telvaxup: no active version; run 'telvaxup use <version>'\" >&2
  exit 1
fi
IFS= read -r version < \"$active\" || :
if [ -z \"$version\" ]; then
  echo \"telvaxup: no active version; run 'telvaxup use <version>'\" >&2
  exit 1
fi
bin=\"$home/versions/$version/bin/{tool}\"
if [ ! -x \"$bin\" ]; then
  echo \"telvaxup: version '$version' is not installed; run 'telvaxup install $version'\" >&2
  exit 1
fi
exec \"$bin\" \"$@\"
"
    )
}

/// Windows `.cmd` shim. `manager_exe` marks the `telvaxup` shim, which calls the
/// real manager binary directly.
pub fn windows_cmd_shim(tool: &str, manager_exe: Option<&Path>) -> String {
    if let Some(exe) = manager_exe {
        return format!(
            "@echo off\r\n\"{}\" %*\r\nexit /b %errorlevel%\r\n",
            exe.to_string_lossy()
        );
    }
    format!(
        "\
@echo off
setlocal
if defined TELVAXUP_HOME (
  set \"TV_HOME=%TELVAXUP_HOME%\"
) else (
  set \"TV_HOME=%USERPROFILE%\\.telvaxup\"
)
if not exist \"%TV_HOME%\\active\" (
  echo telvaxup: no active version; run 'telvaxup use ^<version^>' 1^>^&2
  exit /b 1
)
set /p TV_VERSION=<\"%TV_HOME%\\active\"
if \"%TV_VERSION%\"==\"\" (
  echo telvaxup: no active version; run 'telvaxup use ^<version^>' 1^>^&2
  exit /b 1
)
set \"TV_BIN=%TV_HOME%\\versions\\%TV_VERSION%\\bin\\{tool}.exe\"
if not exist \"%TV_BIN%\" (
  echo telvaxup: version '%TV_VERSION%' is not installed; run 'telvaxup install %TV_VERSION%' 1^>^&2
  exit /b 1
)
\"%TV_BIN%\" %*
exit /b %errorlevel%
"
    )
    .replace('\n', "\r\n")
}

/// Windows `.bat` companion that calls the `.cmd` shim.
pub fn windows_bat_shim(tool: &str) -> String {
    format!("@call \"%~dp0{tool}.cmd\" %*\r\n")
}

fn quote_sh(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Creates or refreshes all shims in `$TELVAXUP_HOME/shims`. Idempotent: files
/// with identical contents are left untouched. Works with no installed version.
pub fn write_shims(home: &Home, manager_exe: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = home.shims_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;

    let mut written = Vec::new();
    #[cfg(windows)]
    {
        for tool in SHIM_TOOLS {
            let manager = (*tool == "telvaxup").then_some(manager_exe);
            let cmd = dir.join(format!("{tool}.cmd"));
            let bat = dir.join(format!("{tool}.bat"));
            write_if_changed(&cmd, &windows_cmd_shim(tool, manager))?;
            write_if_changed(&bat, &windows_bat_shim(tool))?;
            written.push(cmd);
            written.push(bat);
        }
    }
    #[cfg(not(windows))]
    {
        for tool in SHIM_TOOLS {
            let manager = (*tool == "telvaxup").then_some(manager_exe);
            let path = dir.join(tool);
            write_if_changed(&path, &posix_shim(tool, manager))?;
            paths::set_executable(&path)?;
            written.push(path);
        }
    }
    Ok(written)
}

fn write_if_changed(path: &Path, contents: &str) -> Result<(), String> {
    if fs::read_to_string(path).ok().as_deref() == Some(contents) {
        return Ok(());
    }
    paths::atomic_write(path, contents.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posix_version_shims_dispatch_to_active_bin() {
        let sh = posix_shim("telvax", None);
        assert!(sh.starts_with("#!/bin/sh\n"));
        assert!(sh.contains("home=\"${TELVAXUP_HOME:-$HOME/.telvaxup}\""));
        assert!(sh.contains("bin=\"$home/versions/$version/bin/telvax\""));
        assert!(sh.contains("exec \"$bin\" \"$@\""));
        assert!(sh.contains("telvaxup use <version>"));
        assert!(posix_shim("tvpm", None).contains("bin/tvpm"));
    }

    #[test]
    fn posix_manager_shim_execs_real_binary_without_recursion() {
        let sh = posix_shim("telvaxup", Some(Path::new("/opt/telvax/bin/telvaxup")));
        assert_eq!(
            sh,
            "#!/bin/sh\n# telvaxup shim: forward to the installed telvaxup binary\nexec '/opt/telvax/bin/telvaxup' \"$@\"\n"
        );
        assert!(!sh.contains("active"));
        let quoted = posix_shim("telvaxup", Some(Path::new("/tmp/a'b/telvaxup")));
        assert!(quoted.contains("'/tmp/a'\\''b/telvaxup'"));
    }

    #[test]
    fn windows_shims_have_expected_content() {
        let cmd = windows_cmd_shim("telvax", None);
        assert!(cmd.contains("%TELVAXUP_HOME%"));
        assert!(cmd.contains("versions\\%TV_VERSION%\\bin\\telvax.exe"));
        assert!(cmd.contains("%*"));
        let mgr = windows_cmd_shim("telvaxup", Some(Path::new("C:\\telvax\\bin\\telvaxup.exe")));
        assert!(mgr.contains("\"C:\\telvax\\bin\\telvaxup.exe\" %*"));
        assert!(!mgr.contains("active"));
        assert_eq!(windows_bat_shim("tvpm"), "@call \"%~dp0tvpm.cmd\" %*\r\n");
    }

    #[test]
    fn write_shims_is_idempotent_and_needs_no_installed_version() {
        let root = std::env::temp_dir().join(format!(
            "telvaxup-shims-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let home = Home::new(root.clone());
        let exe = Path::new("/usr/local/bin/telvaxup");
        let first = write_shims(&home, exe).unwrap();
        let second = write_shims(&home, exe).unwrap();
        assert_eq!(first.len(), second.len());
        assert_eq!(first, second);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for path in &first {
                assert_ne!(fs::metadata(path).unwrap().permissions().mode() & 0o111, 0);
            }
            assert_eq!(
                fs::read_to_string(first[0].clone()).unwrap(),
                posix_shim("telvax", None)
            );
            assert_eq!(
                fs::read_to_string(home.shims_dir().join("telvaxup")).unwrap(),
                posix_shim("telvaxup", Some(exe))
            );
        }
        fs::remove_dir_all(root).unwrap();
    }
}
