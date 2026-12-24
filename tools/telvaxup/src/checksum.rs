//! SHA-256 verification of downloaded release archives.

use std::fmt::Write;

use sha2::{Digest, Sha256};

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Extracts the 64-hex-digit digest from a `.sha256` file. Accepts the coreutils
/// format (`<hex>  <file>`), a bare digest, and BSD's `SHA256 (<file>) = <hex>`.
pub fn parse_checksum(text: &str) -> Result<String, String> {
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let candidate = if let Some(rest) = line.strip_prefix("SHA256 (") {
            rest.split_once(") = ")
                .map(|(_, digest)| digest.trim())
                .unwrap_or(line)
        } else {
            line.split_whitespace().next().unwrap_or(line)
        };
        if is_sha256_hex(candidate) {
            return Ok(candidate.to_ascii_lowercase());
        }
    }
    Err("checksum file does not contain a SHA-256 digest".into())
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Verifies `bytes` against a `.sha256` file's contents.
pub fn verify(bytes: &[u8], checksum_text: &str) -> Result<(), String> {
    let expected = parse_checksum(checksum_text)?;
    let got = sha256_hex(bytes);
    if got != expected {
        return Err(format!(
            "SHA-256 mismatch (expected {expected}, got {got}); nothing was installed"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // SHA-256 of "abc".
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn hashes_known_input() {
        assert_eq!(sha256_hex(b"abc"), ABC);
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn parses_common_checksum_formats() {
        assert_eq!(parse_checksum(ABC).unwrap(), ABC);
        assert_eq!(
            parse_checksum(&format!("{ABC}  telvax-x86_64.tar.gz\n")).unwrap(),
            ABC
        );
        assert_eq!(
            parse_checksum(&format!("SHA256 (telvax.zip) = {}\n", ABC.to_uppercase())).unwrap(),
            ABC
        );
        assert!(parse_checksum("not a digest").is_err());
    }

    #[test]
    fn verifies_and_rejects_mismatches() {
        assert!(verify(b"abc", &format!("{ABC}  telvax.tar.gz")).is_ok());
        let err = verify(b"def", &format!("{ABC}  telvax.tar.gz")).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert!(err.contains("nothing was installed"), "{err}");
    }
}
