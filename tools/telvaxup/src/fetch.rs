//! Downloading release assets over HTTP(S) or from a local `file://` mirror.

use std::fs;
use std::io::Read;
use std::path::PathBuf;

pub const DEFAULT_DOWNLOAD_BASE: &str = "https://github.com/telvax/telvax/releases";

/// `https://github.com/telvax/telvax/releases/download/v1.0.5/telvax-<target>.tar.gz`
/// (with `TELVAX_DOWNLOAD_BASE` replacing the releases base).
pub fn release_url(base: &str, version: &str, asset: &str, target: &str, ext: &str) -> String {
    format!(
        "{}/download/v{}/{}-{}.{}",
        base.trim_end_matches('/'),
        version.trim_start_matches('v'),
        asset,
        target,
        ext
    )
}

pub fn get(url: &str) -> Result<Vec<u8>, String> {
    if let Some(path) = url.strip_prefix("file://") {
        let path = file_url_path(path)?;
        return fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()));
    }
    let agent: ureq::Agent = ureq::Agent::config_builder().build().into();
    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("request to {url} failed: {e}"))?;
    let mut reader = resp
        .body_mut()
        .with_config()
        .limit(512 * 1024 * 1024)
        .reader();
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {url}: {e}"))?;
    Ok(bytes)
}

/// Converts the part after `file://` into a path. Handles `file:///abs/path`,
/// `file://localhost/abs/path` and simple percent escapes.
fn file_url_path(rest: &str) -> Result<PathBuf, String> {
    let raw = rest
        .strip_prefix("localhost/")
        .or_else(|| rest.strip_prefix('/'))
        .unwrap_or(rest);
    let mut decoded = Vec::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            decoded.push(byte);
            i += 3;
            continue;
        }
        decoded.push(bytes[i]);
        i += 1;
    }
    let text =
        String::from_utf8(decoded).map_err(|e| format!("invalid UTF-8 in file:// URL: {e}"))?;
    #[cfg(windows)]
    {
        // file:///C:/path -> C:\path
        let text = text.trim_start_matches('/');
        return Ok(PathBuf::from(text));
    }
    #[cfg(not(windows))]
    {
        Ok(PathBuf::from(format!("/{text}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_release_urls() {
        assert_eq!(
            release_url(
                DEFAULT_DOWNLOAD_BASE,
                "1.0.5",
                "telvax",
                "x86_64-unknown-linux-gnu",
                "tar.gz"
            ),
            "https://github.com/telvax/telvax/releases/download/v1.0.5/telvax-x86_64-unknown-linux-gnu.tar.gz"
        );
        assert_eq!(
            release_url(
                "http://127.0.0.1:8000/releases/",
                "1.1.0-rc.2",
                "telvax-lite",
                "x86_64-pc-windows-msvc",
                "zip"
            ),
            "http://127.0.0.1:8000/releases/download/v1.1.0-rc.2/telvax-lite-x86_64-pc-windows-msvc.zip"
        );
    }

    #[cfg(unix)]
    #[test]
    fn reads_file_url_with_escapes() {
        let dir = std::env::temp_dir().join(format!("telvaxup-fetch-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a b.txt");
        fs::write(&file, b"hello").unwrap();
        let url = format!("file://{}", file.to_str().unwrap().replace(' ', "%20"));
        assert_eq!(get(&url).unwrap(), b"hello");
        fs::remove_dir_all(dir).unwrap();
    }
}
