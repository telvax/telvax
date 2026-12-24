//! Minimal archive extraction for release assets (`.tar.gz` and `.zip`).
//! Only the known tool binaries are unpacked, so traversal paths are ignored.

use std::fs;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;

const TOOLS: &[&str] = &["telvax", "tvpm", "telvaxup"];

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Returns the bare file name if it is one of the known tool binaries.
fn wanted_name(name: &str) -> Option<&str> {
    let base = name
        .rsplit('/')
        .next()
        .unwrap_or(name)
        .rsplit('\\')
        .next()
        .unwrap_or(name);
    for tool in TOOLS {
        if base == *tool || base == format!("{tool}.exe") {
            return Some(base);
        }
    }
    None
}

pub fn extract_tar_gz(bytes: &[u8], dest: &Path) -> Result<Vec<String>, String> {
    let mut archive = tar::Archive::new(GzDecoder::new(bytes));
    let entries = archive
        .entries()
        .map_err(|e| format!("cannot read tar.gz archive: {e}"))?;
    let mut extracted = Vec::new();
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("cannot read tar.gz entry: {e}"))?;
        let path = entry
            .path()
            .map_err(|e| format!("invalid path in archive: {e}"))?
            .to_string_lossy()
            .into_owned();
        let Some(file_name) = wanted_name(&path) else {
            continue;
        };
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let out = dest.join(file_name);
        let mut file =
            fs::File::create(&out).map_err(|e| format!("cannot create {}: {e}", out.display()))?;
        std::io::copy(&mut entry, &mut file).map_err(|e| format!("cannot extract {path}: {e}"))?;
        extracted.push(file_name.to_string());
    }
    Ok(extracted)
}

/// Extracts stored (method 0) or deflated (method 8) entries from a ZIP archive
/// using only `flate2`, avoiding a heavy zip dependency.
pub fn extract_zip(bytes: &[u8], dest: &Path) -> Result<Vec<String>, String> {
    let eocd =
        find_eocd(bytes).ok_or("invalid .zip archive: no end-of-central-directory record")?;
    let count = u16_at(bytes, eocd + 10) as usize;
    let cd_size = u32_at(bytes, eocd + 12) as usize;
    let cd_offset = u32_at(bytes, eocd + 16) as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or("invalid .zip archive: central directory overflow")?;
    if cd_end > bytes.len() {
        return Err("invalid .zip archive: central directory out of bounds".into());
    }

    let mut extracted = Vec::new();
    let mut pos = cd_offset;
    for _ in 0..count {
        if pos + 46 > cd_end || &bytes[pos..pos + 4] != b"PK\x01\x02" {
            return Err("invalid .zip archive: bad central directory entry".into());
        }
        let method = u16_at(bytes, pos + 10);
        let comp_size = u32_at(bytes, pos + 20) as usize;
        let name_len = u16_at(bytes, pos + 28) as usize;
        let extra_len = u16_at(bytes, pos + 30) as usize;
        let comment_len = u16_at(bytes, pos + 32) as usize;
        let local_offset = u32_at(bytes, pos + 42) as usize;
        let name_end = pos
            .checked_add(46)
            .and_then(|p| p.checked_add(name_len))
            .ok_or("invalid .zip archive: entry name overflow")?;
        let name = String::from_utf8_lossy(&bytes[pos + 46..name_end]);
        pos = name_end
            .checked_add(extra_len)
            .and_then(|p| p.checked_add(comment_len))
            .ok_or("invalid .zip archive: next entry overflow")?;

        let Some(file_name) = wanted_name(&name) else {
            continue;
        };
        if local_offset + 30 > bytes.len()
            || &bytes[local_offset..local_offset + 4] != b"PK\x03\x04"
        {
            return Err(format!("invalid .zip archive: bad local header for {name}"));
        }
        let local_name_len =
            u16::from_le_bytes([bytes[local_offset + 26], bytes[local_offset + 27]]) as usize;
        let local_extra_len =
            u16::from_le_bytes([bytes[local_offset + 28], bytes[local_offset + 29]]) as usize;
        let data_start = local_offset + 30 + local_name_len + local_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or("invalid .zip archive: data overflow")?;
        if data_end > bytes.len() {
            return Err(format!("invalid .zip archive: truncated data for {name}"));
        }
        let compressed = &bytes[data_start..data_end];
        let out = dest.join(file_name);
        match method {
            0 => fs::write(&out, compressed)
                .map_err(|e| format!("cannot write {}: {e}", out.display()))?,
            8 => {
                let mut decoder = flate2::read::DeflateDecoder::new(compressed);
                let mut plain = Vec::new();
                decoder
                    .read_to_end(&mut plain)
                    .map_err(|e| format!("cannot decompress {name}: {e}"))?;
                fs::write(&out, &plain)
                    .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
            }
            other => {
                return Err(format!(
                    "unsupported .zip compression method {other} for {name}"
                ));
            }
        }
        extracted.push(file_name.to_string());
    }
    Ok(extracted)
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    let search_from = bytes.len().saturating_sub(65557);
    for i in (search_from..bytes.len()).rev() {
        if i + 22 <= bytes.len() && &bytes[i..i + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([bytes[i + 20], bytes[i + 21]]) as usize;
            if i + 22 + comment_len == bytes.len() {
                return Some(i);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "telvaxup-archive-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn wanted_name_accepts_bare_bin_and_exe() {
        assert_eq!(wanted_name("telvax"), Some("telvax"));
        assert_eq!(wanted_name("bin/tvpm.exe"), Some("tvpm.exe"));
        assert_eq!(wanted_name("../evil/telvaxup.exe"), Some("telvaxup.exe"));
        assert_eq!(wanted_name("README.md"), None);
        assert_eq!(wanted_name("telvax.orig"), None);
    }

    #[test]
    fn extracts_tar_gz_and_ignores_other_entries() {
        let root = temp_dir("tar");
        let mut tar_bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_bytes);
            for (name, data) in [
                ("bin/telvax", &b"#!/bin/sh\necho telvax\n"[..]),
                ("bin/tvpm", &b"#!/bin/sh\necho tvpm\n"[..]),
                ("README.md", &b"ignore me"[..]),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o755);
                header.set_cksum();
                builder.append_data(&mut header, name, data).unwrap();
            }
            builder.finish().unwrap();
        }
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        use std::io::Write;
        gz.write_all(&tar_bytes).unwrap();
        let archive = gz.finish().unwrap();

        let out = root.join("out");
        fs::create_dir_all(&out).unwrap();
        let got = extract_tar_gz(&archive, &out).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(
            fs::read_to_string(out.join("telvax")).unwrap(),
            "#!/bin/sh\necho telvax\n"
        );
        assert_eq!(
            fs::read_to_string(out.join("tvpm")).unwrap(),
            "#!/bin/sh\necho tvpm\n"
        );
        assert!(!out.join("README.md").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn extracts_stored_and_deflated_zip_entries() {
        // Build a tiny ZIP by hand: `telvax` stored, `tvpm.exe` deflated.
        let telvax_data = b"#!/bin/sh\necho telvax\n";
        let tvpm_data = b"MZ-fake-tvpm";
        let mut deflated = Vec::new();
        {
            use std::io::Write;
            let mut enc =
                flate2::write::DeflateEncoder::new(&mut deflated, flate2::Compression::fast());
            enc.write_all(tvpm_data).unwrap();
            let _ = enc.finish();
        }
        let mut zip = Vec::new();
        type ZipEntry<'a> = (String, u16, &'a [u8], &'a [u8], u32);
        let mut entries: Vec<ZipEntry<'_>> = Vec::new();
        // Local file headers first.
        for (name, method, data, raw, _) in [
            (
                "telvax".to_string(),
                0u16,
                &telvax_data[..],
                &telvax_data[..],
                0u32,
            ),
            (
                "bin/tvpm.exe".to_string(),
                8u16,
                &tvpm_data[..],
                &deflated[..],
                0u32,
            ),
        ] {
            let offset = zip.len() as u32;
            entries.push((name.clone(), method, data, raw, offset));
            zip.extend_from_slice(b"PK\x03\x04");
            zip.extend_from_slice(&20u16.to_le_bytes()); // version needed
            zip.extend_from_slice(&0u16.to_le_bytes()); // flags
            zip.extend_from_slice(&method.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes()); // mod time
            zip.extend_from_slice(&0u16.to_le_bytes()); // mod date
            zip.extend_from_slice(&0u32.to_le_bytes()); // crc (unused by extractor)
            zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes()); // extra
            zip.extend_from_slice(name.as_bytes());
            zip.extend_from_slice(raw);
        }
        let cd_offset = zip.len() as u32;
        for (name, method, data, raw, local_offset) in &entries {
            zip.extend_from_slice(b"PK\x01\x02");
            zip.extend_from_slice(&20u16.to_le_bytes()); // version made by
            zip.extend_from_slice(&20u16.to_le_bytes()); // version needed
            zip.extend_from_slice(&0u16.to_le_bytes()); // flags
            zip.extend_from_slice(&method.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes()); // crc
            zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes()); // extra
            zip.extend_from_slice(&0u16.to_le_bytes()); // comment
            zip.extend_from_slice(&0u16.to_le_bytes()); // disk
            zip.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            zip.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            zip.extend_from_slice(&local_offset.to_le_bytes());
            zip.extend_from_slice(name.as_bytes());
        }
        let cd_size = zip.len() as u32 - cd_offset;
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let root = temp_dir("zip");
        let got = extract_zip(&zip, &root).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(fs::read(root.join("telvax")).unwrap(), telvax_data);
        assert_eq!(fs::read(root.join("tvpm.exe")).unwrap(), tvpm_data);
        fs::remove_dir_all(root).unwrap();
    }
}
