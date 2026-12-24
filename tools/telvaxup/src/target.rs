//! Host target detection matching the release asset names.

/// Release targets with prebuilt archives.
pub const SUPPORTED_TARGETS: &[&str] = &[
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
    "x86_64-pc-windows-gnu",
];

/// Maps a Rust OS/arch pair to a release target triple.
pub fn target_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("macos", "aarch64") => Some("aarch64-apple-darwin"),
        ("macos", "x86_64") => Some("x86_64-apple-darwin"),
        ("linux", "aarch64") => Some("aarch64-unknown-linux-gnu"),
        ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
        ("windows", "x86_64") => {
            if cfg!(target_env = "gnu") {
                Some("x86_64-pc-windows-gnu")
            } else {
                Some("x86_64-pc-windows-msvc")
            }
        }
        _ => None,
    }
}

pub fn is_supported_target(target: &str) -> bool {
    SUPPORTED_TARGETS.contains(&target)
}

/// Returns `TELVAXUP_TARGET` when set (useful for cross-platform installs and tests),
/// otherwise the host target.
pub fn detect_target() -> Result<String, String> {
    if let Ok(override_target) = std::env::var("TELVAXUP_TARGET") {
        let t = override_target.trim();
        if !t.is_empty() {
            if is_supported_target(t) {
                return Ok(t.to_string());
            }
            return Err(format!(
                "unsupported target `{t}` in TELVAXUP_TARGET (supported: {})",
                SUPPORTED_TARGETS.join(", ")
            ));
        }
    }
    target_for(std::env::consts::OS, std::env::consts::ARCH)
        .map(str::to_string)
        .ok_or_else(|| {
            format!(
                "no prebuilt binary for {}-{} (supported: {})",
                std::env::consts::OS,
                std::env::consts::ARCH,
                SUPPORTED_TARGETS.join(", ")
            )
        })
}

/// Archive extension for a target triple.
pub fn archive_ext(target: &str) -> &'static str {
    if target.contains("windows") {
        "zip"
    } else {
        "tar.gz"
    }
}

/// Executable suffix for a target triple.
pub fn exe_suffix(target: &str) -> &'static str {
    if target.contains("windows") {
        ".exe"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_known_hosts() {
        assert_eq!(target_for("macos", "aarch64"), Some("aarch64-apple-darwin"));
        assert_eq!(target_for("macos", "x86_64"), Some("x86_64-apple-darwin"));
        assert_eq!(
            target_for("linux", "aarch64"),
            Some("aarch64-unknown-linux-gnu")
        );
        assert_eq!(
            target_for("linux", "x86_64"),
            Some("x86_64-unknown-linux-gnu")
        );
        assert!(matches!(
            target_for("windows", "x86_64"),
            Some("x86_64-pc-windows-msvc" | "x86_64-pc-windows-gnu")
        ));
        assert_eq!(target_for("freebsd", "x86_64"), None);
        assert_eq!(target_for("linux", "riscv64"), None);
    }

    #[test]
    fn extensions_and_suffixes_match_target() {
        for t in SUPPORTED_TARGETS {
            assert!(is_supported_target(t));
        }
        assert_eq!(archive_ext("x86_64-unknown-linux-gnu"), "tar.gz");
        assert_eq!(archive_ext("x86_64-pc-windows-msvc"), "zip");
        assert_eq!(exe_suffix("x86_64-unknown-linux-gnu"), "");
        assert_eq!(exe_suffix("x86_64-pc-windows-msvc"), ".exe");
    }
}
