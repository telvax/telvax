//! Native capability packages: installable shared libraries such as ONNX Runtime.
//!
//! A capability is published in the registry as `caps/<name>-<version>.toml`:
//!
//! ```toml
//! [package]
//! name = "onnx-runtime"
//! version = "1.32.0"
//! type = "native"
//! onnx-runtime = "1.32"      # the ONNX Runtime minor version the binary expects
//!
//! [download]
//! url = "https://example.org/releases/v{version}/"
//!
//! [artifacts]
//! x86_64-unknown-linux-gnu = "libonnxruntime.so.1.32.0"
//! aarch64-apple-darwin = "libonnxruntime.1.32.0.dylib"
//! ```
//!
//! The file named in `[artifacts]` is fetched from `url`, together with a `.sha256` sidecar, and the
//! download is refused unless the two agree. The library is installed under
//! `$TELVAX_CAP_PATH/<target>/<name>-<version>/`, or `~/.telvax/caps/...` when that variable is unset.
//! A registry directory can hold the source files next to the manifest (a relative `url` resolves
//! against `caps/`), which is how the tests run without a network.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};

use crate::registry::{Registry, sha256_hex};

/// The ONNX Runtime minor version the `ort` build of this binary expects. A capability that declares
/// another one is refused. `TVPM_EXPECTED_ONNX_RUNTIME` can override it (used by the tests).
pub const EXPECTED_ONNX_RUNTIME: &str = "1.32";

/// Written into every install directory so `tvpm caps` and `tvpm remove` can find it again.
const METADATA: &str = ".tvpm-capability.json";

/// Capability names are artifact names (`onnx-runtime`), not importable module names, so they may
/// contain a single `-` as well as `_`.
fn validate_cap_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.starts_with(|c: char| c.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        && !name.contains("--")
        && !name.contains("__")
        && !name.ends_with(['-', '_']);
    if ok {
        Ok(())
    } else {
        Err(format!(
            "invalid capability name `{name}`: use lowercase letters, digits and single `-` or `_`, starting with a letter"
        ))
    }
}

/// The manifest of one version of a native capability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeManifest {
    pub package: NativePackage,
    /// Where the artifacts come from. A URL (`https://`), or a local directory for a fixture.
    #[serde(default)]
    pub download: Option<Download>,
    /// Rust target triple -> asset file name.
    #[serde(default)]
    pub artifacts: BTreeMap<String, String>,
    /// Set when read from a registry directory, so a relative `url` resolves against it.
    #[serde(skip)]
    pub base_dir: Option<PathBuf>,
}

/// `[package]` of a native manifest. `type` is `native`; `onnx-runtime` is the runtime minor version
/// the artifact was built for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativePackage {
    pub name: String,
    pub version: Version,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(
        rename = "onnx-runtime",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub onnx_runtime: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// `[download]` of a native manifest. `{version}` and `{target}` in `url` are expanded.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Download {
    pub url: String,
}

/// What `tvpm caps` reports, and what is written to `METADATA` at install time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Installed {
    pub name: String,
    pub version: Version,
    pub target: String,
    pub filename: String,
    pub sha256: String,
    /// The install directory, kept in sync with the file's actual location when read back.
    pub dir: PathBuf,
}

impl NativeManifest {
    /// Parses and checks a capability manifest. `base_dir` is the `caps/` directory it came from.
    pub fn parse(text: &str, base_dir: Option<PathBuf>) -> Result<Self, String> {
        let mut m: Self = toml::from_str(text)
            .map_err(|e| format!("invalid native capability manifest: {}", e.message()))?;
        m.base_dir = base_dir;
        validate_cap_name(&m.package.name)?;
        if m.package.kind != "native" {
            return Err(format!(
                "`{}` is a `{}` package, not a native capability",
                m.package.name, m.package.kind
            ));
        }
        if m.artifacts.is_empty() {
            return Err(format!(
                "native capability `{}` has no [artifacts]",
                m.package.name
            ));
        }
        for (target, file) in &m.artifacts {
            if target.trim().is_empty() || file.trim().is_empty() {
                return Err(format!(
                    "native capability `{}` has an empty artifact entry",
                    m.package.name
                ));
            }
        }
        Ok(m)
    }
}

/// The Rust target triple this binary installs for. `TELVAX_TARGET` overrides the mapping.
pub fn current_target() -> String {
    if let Ok(t) = std::env::var("TELVAX_TARGET")
        && !t.trim().is_empty()
    {
        return t;
    }
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu".to_string(),
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu".to_string(),
        ("macos", "x86_64") => "x86_64-apple-darwin".to_string(),
        ("macos", "aarch64") => "aarch64-apple-darwin".to_string(),
        ("windows", "x86_64") => "x86_64-pc-windows-msvc".to_string(),
        (os, arch) => format!("{arch}-unknown-{os}-gnu"),
    }
}

/// The ONNX Runtime version this binary was built against (overridable for tests).
pub fn expected_onnx_runtime() -> String {
    std::env::var("TVPM_EXPECTED_ONNX_RUNTIME")
        .unwrap_or_else(|_| EXPECTED_ONNX_RUNTIME.to_string())
}

/// The `major.minor` of a version such as `1.32` or `1.32.0`.
fn minor(v: &str) -> Option<(u64, u64)> {
    let mut parts = v.trim().split('.');
    let major = parts.next()?.trim().parse::<u64>().ok()?;
    let minor = parts.next()?.trim().parse::<u64>().ok()?;
    Some((major, minor))
}

/// Refuses a capability whose ONNX Runtime minor version differs from the binary's, naming both.
fn check_compatibility(m: &NativeManifest) -> Result<(), String> {
    let Some(declared) = m.package.onnx_runtime.as_deref() else {
        return Ok(());
    };
    let expected = expected_onnx_runtime();
    if minor(declared) == minor(&expected) {
        return Ok(());
    }
    Err(format!(
        "`{}` {} needs ONNX Runtime {}, but this telvax binary expects ONNX Runtime {}; install a capability for {}",
        m.package.name, m.package.version, declared, expected, expected
    ))
}

/// The base directory of installed capabilities.
pub fn cap_path() -> PathBuf {
    if let Some(p) = std::env::var_os("TELVAX_CAP_PATH") {
        return PathBuf::from(p);
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".telvax").join("caps")
}

/// Where one version of a capability is installed.
pub fn install_dir(name: &str, version: &Version, target: &str) -> PathBuf {
    cap_path().join(target).join(format!("{name}-{version}"))
}

/// Picks the newest manifest that satisfies `req`, or explains why none does.
pub fn select<'a>(
    manifests: &'a [NativeManifest],
    req: Option<&VersionReq>,
    name: &str,
) -> Result<&'a NativeManifest, String> {
    let mut candidates: Vec<&NativeManifest> = manifests
        .iter()
        .filter(|m| req.is_none_or(|r| r.matches(&m.package.version)))
        .collect();
    candidates.sort_by(|a, b| b.package.version.cmp(&a.package.version));
    candidates.first().copied().ok_or_else(|| {
        if manifests.is_empty() {
            format!("`{name}` is not a native capability in this registry")
        } else {
            let available: Vec<String> = manifests
                .iter()
                .map(|m| m.package.version.to_string())
                .collect();
            format!(
                "no version of native capability `{name}` matches {}; available: {}",
                req.map_or("*".to_string(), |r| r.to_string()),
                available.join(", ")
            )
        }
    })
}

/// Expands `{version}` and `{target}`, then joins the asset filename to the source directory.
fn source(
    base: &str,
    file: &str,
    version: &Version,
    target: &str,
    base_dir: Option<&Path>,
) -> String {
    let base = base
        .replace("{version}", &version.to_string())
        .replace("{target}", target);
    let joined = if base.ends_with('/') {
        format!("{base}{file}")
    } else {
        format!("{base}/{file}")
    };
    if joined.contains("://") || Path::new(&joined).is_absolute() {
        joined
    } else if let Some(dir) = base_dir {
        dir.join(&joined).to_string_lossy().into_owned()
    } else {
        joined
    }
}

/// Downloads a URL over HTTPS, or reads a local fixture file. Plain HTTP is allowed for a loopback
/// test server only; every real artifact must come over HTTPS.
fn fetch(from: &str) -> Result<Vec<u8>, String> {
    if let Some((scheme, rest)) = from.split_once("://") {
        let loopback = rest
            .split('/')
            .next()
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("");
        match scheme {
            "https" => http_get(from),
            "http" if matches!(loopback, "127.0.0.1" | "localhost" | "[::1]") => http_get(from),
            _ => Err(format!(
                "artifact source `{from}` must use https:// (plain http is only for a local test server)"
            )),
        }
    } else {
        std::fs::read(from).map_err(|e| format!("cannot read artifact `{from}`: {e}"))
    }
}

fn http_get(url: &str) -> Result<Vec<u8>, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder().build().into();
    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("request to {url} failed: {e}"))?;
    // `read_to_vec` caps the body at ureq's 10 MiB default. Native capabilities are shared libraries
    // (ONNX Runtime is tens of MB), so read through a reader with an explicit, generous limit instead.
    let mut reader = resp
        .body_mut()
        .with_config()
        .limit(512 * 1024 * 1024)
        .reader();
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut reader, &mut bytes)
        .map_err(|e| format!("cannot read {url}: {e}"))?;
    Ok(bytes)
}

/// The hash in a `.sha256` sidecar, either bare or in the `hash  filename` form.
fn parse_sidecar(bytes: &[u8]) -> Result<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let hash = text
        .split_whitespace()
        .next()
        .ok_or_else(|| "the .sha256 file is empty".to_string())?
        .to_ascii_lowercase();
    if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "the .sha256 file is not a SHA-256 hash: {}",
            text.trim()
        ));
    }
    Ok(hash)
}

/// Installs a capability named `spec` (`name` or `name@requirement`) from `reg`.
pub fn install(reg: &dyn Registry, spec: &str) -> Result<Installed, String> {
    let (name, req) = match spec.split_once('@') {
        Some((n, v)) => {
            let r: VersionReq = v
                .parse()
                .map_err(|e| format!("bad version requirement `{v}`: {e}"))?;
            (n.to_string(), Some(r))
        }
        None => (spec.to_string(), None),
    };
    validate_cap_name(&name)?;
    let manifests = reg.capabilities(&name)?;
    let m = select(&manifests, req.as_ref(), &name)?;
    check_compatibility(m)?;

    let target = current_target();
    let file = m.artifacts.get(&target).ok_or_else(|| {
        format!(
            "`{}` {} has no artifact for target `{target}`; it has: {}",
            m.package.name,
            m.package.version,
            m.artifacts.keys().cloned().collect::<Vec<_>>().join(", ")
        )
    })?;
    let base = m
        .download
        .as_ref()
        .map(|d| d.url.as_str())
        .ok_or_else(|| format!("native capability `{name}` has no [download] URL"))?;
    let artifact = source(
        base,
        file,
        &m.package.version,
        &target,
        m.base_dir.as_deref(),
    );
    let bytes = fetch(&artifact)?;
    let expected = parse_sidecar(&fetch(&format!("{artifact}.sha256"))?)?;
    let actual = sha256_hex(&bytes);
    if actual != expected {
        return Err(format!(
            "checksum mismatch for `{file}`: the .sha256 says {expected}, the download is {actual}"
        ));
    }

    let dir = install_dir(&m.package.name, &m.package.version, &target);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let dest = dir.join(file);
    std::fs::write(&dest, &bytes).map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
    let item = Installed {
        name: m.package.name.clone(),
        version: m.package.version.clone(),
        target,
        filename: file.clone(),
        sha256: actual,
        dir: dir.clone(),
    };
    let meta = serde_json::to_string_pretty(&item)
        .map_err(|e| format!("cannot write install metadata: {e}"))?;
    std::fs::write(dir.join(METADATA), meta)
        .map_err(|e| format!("cannot write {}: {e}", dir.join(METADATA).display()))?;
    Ok(item)
}

/// The capabilities installed under `TELVAX_CAP_PATH` (or `~/.telvax/caps`), sorted.
pub fn installed() -> Result<Vec<Installed>, String> {
    let mut out = Vec::new();
    let mut stack = vec![cap_path()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|s| s.to_str()) == Some(METADATA) {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                let mut item: Installed = serde_json::from_str(&text)
                    .map_err(|e| format!("{} is not valid: {e}", path.display()))?;
                item.dir = path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| dir.clone());
                out.push(item);
            }
        }
    }
    out.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then(a.version.cmp(&b.version))
            .then(a.target.cmp(&b.target))
    });
    Ok(out)
}

/// Whether `name` has an installed capability (used to disambiguate `tvpm remove`).
pub fn is_installed(name: &str) -> bool {
    installed().is_ok_and(|items| items.iter().any(|i| i.name == name))
}

/// A name with a `-` cannot be a Telvax dependency (those are `snake_case`), so it can only name a
/// capability. This lets `tvpm remove onnx-runtime` explain a missing capability without a lookup.
pub fn is_capability_name(name: &str) -> bool {
    name.contains('-') && validate_cap_name(name).is_ok()
}

/// Removes every installed version of `name`, returning the directories that were removed.
pub fn remove(name: &str) -> Result<Vec<PathBuf>, String> {
    let found: Vec<Installed> = installed()?
        .into_iter()
        .filter(|i| i.name == name)
        .collect();
    if found.is_empty() {
        return Err(format!("`{name}` is not an installed capability"));
    }
    let mut removed = Vec::new();
    for item in &found {
        std::fs::remove_dir_all(&item.dir)
            .map_err(|e| format!("cannot remove {}: {e}", item.dir.display()))?;
        removed.push(item.dir.clone());
    }
    Ok(removed)
}

/// `tvpm install <name>[@version]`: prints the installed path and version.
pub fn install_command(reg: &dyn Registry, spec: &str) -> Result<(), String> {
    let item = install(reg, spec)?;
    println!("installed {} {}", item.name, item.version);
    println!("  target: {}", item.target);
    println!("  path:   {}", item.dir.display());
    Ok(())
}

/// `tvpm caps`.
pub fn list_command() -> Result<(), String> {
    let items = installed()?;
    if items.is_empty() {
        println!("no capabilities installed");
        return Ok(());
    }
    for item in items {
        println!(
            "{} {}  {}  {}",
            item.name,
            item.version,
            item.target,
            item.dir.display()
        );
    }
    Ok(())
}

/// `tvpm remove <name>` for an installed capability.
pub fn remove_command(name: &str) -> Result<(), String> {
    for dir in remove(name)? {
        println!("removed {}", dir.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"
[package]
name = "onnx-runtime"
version = "1.32.0"
type = "native"
onnx-runtime = "1.32"

[download]
url = "artifacts"

[artifacts]
x86_64-unknown-linux-gnu = "libonnxruntime.so.1.32.0"
aarch64-apple-darwin = "libonnxruntime.1.32.0.dylib"
"#;

    #[test]
    fn a_native_manifest_parses_and_checks_its_shape() {
        let m = NativeManifest::parse(MANIFEST, Some(PathBuf::from("/reg/caps"))).unwrap();
        assert_eq!(m.package.name, "onnx-runtime");
        assert_eq!(m.package.version, Version::new(1, 32, 0));
        assert_eq!(m.package.onnx_runtime.as_deref(), Some("1.32"));
        assert_eq!(m.artifacts.len(), 2);
        assert_eq!(m.base_dir, Some(PathBuf::from("/reg/caps")));
        assert!(
            NativeManifest::parse(
                &MANIFEST.replace("type = \"native\"", "type = \"library\""),
                None
            )
            .unwrap_err()
            .contains("not a native capability")
        );
        assert!(
            NativeManifest::parse(&MANIFEST.replace("[artifacts]", "[nothing]"), None)
                .unwrap_err()
                .contains("no [artifacts]")
        );
    }

    #[test]
    fn the_expected_minor_version_is_compared() {
        assert_eq!(minor("1.32"), Some((1, 32)));
        assert_eq!(minor("1.32.0"), Some((1, 32)));
        assert_eq!(minor("nope"), None);
        let m = NativeManifest::parse(MANIFEST, None).unwrap();
        assert!(check_compatibility(&m).is_ok());
        let other = NativeManifest::parse(
            &MANIFEST.replace("onnx-runtime = \"1.32\"", "onnx-runtime = \"1.33\""),
            None,
        )
        .unwrap();
        let e = check_compatibility(&other).unwrap_err();
        assert!(e.contains("1.33") && e.contains("1.32"), "{e}");
    }

    #[test]
    fn sidecars_and_source_paths_are_read() {
        let hash = sha256_hex(b"a library");
        assert_eq!(
            parse_sidecar(format!("{hash}  lib.so\n").as_bytes()).unwrap(),
            hash
        );
        assert_eq!(parse_sidecar(hash.as_bytes()).unwrap(), hash);
        assert!(parse_sidecar(b"not a hash").is_err());
        let v = Version::new(1, 32, 0);
        assert_eq!(
            source(
                "https://x/v{version}/",
                "lib.so",
                &v,
                "aarch64-apple-darwin",
                None
            ),
            "https://x/v1.32.0/lib.so"
        );
        assert_eq!(
            source("artifacts", "lib.so", &v, "x", Some(Path::new("/reg/caps"))),
            PathBuf::from("/reg/caps")
                .join("artifacts/lib.so")
                .to_string_lossy()
                .as_ref()
        );
    }

    #[test]
    fn selection_picks_the_newest_matching_version() {
        let make = |v: &str| {
            NativeManifest::parse(
                &MANIFEST.replace("version = \"1.32.0\"", &format!("version = \"{v}\"")),
                None,
            )
            .unwrap()
        };
        let all = [make("1.30.0"), make("1.32.0")];
        assert_eq!(
            select(&all, None, "onnx-runtime").unwrap().package.version,
            Version::new(1, 32, 0)
        );
        assert_eq!(
            select(&all, Some(&"^1.30".parse().unwrap()), "onnx-runtime")
                .unwrap()
                .package
                .version,
            Version::new(1, 32, 0)
        );
        let e = select(&all, Some(&"^2".parse().unwrap()), "onnx-runtime").unwrap_err();
        assert!(e.contains("^2") && e.contains("1.30.0, 1.32.0"), "{e}");
        assert!(
            select(&[], None, "nope")
                .unwrap_err()
                .contains("not a native capability")
        );
    }
}
