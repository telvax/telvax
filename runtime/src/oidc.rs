//! Native OIDC/JWT verification (`std.oidc.verify`) for `@endpoint` gateways.
//!
//! Verifies an RS256 signed token against a JWKS document, checks `iss`, `aud` and `exp`,
//! and returns the claim object as JSON `Text`. No Python bridge, no external CLI.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use base64::Engine;
use ring::signature::{RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey};

use crate::RuntimeError;
use crate::value::Value;

const B64: base64::engine::general_purpose::GeneralPurpose =
    base64::engine::general_purpose::URL_SAFE_NO_PAD;

fn err(msg: impl Into<String>) -> Result<Value, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn b64url(s: &str) -> Result<Vec<u8>, String> {
    B64.decode(s)
        .map_err(|e| format!("invalid base64url in JWT: {e}"))
}

/// Builds a DER SubjectPublicKeyInfo for an RSA public key from its JWKS `n` and `e` fields.
fn rsa_spki(n: &[u8], e: &[u8]) -> Result<Vec<u8>, String> {
    fn len(n: usize) -> Vec<u8> {
        if n < 128 {
            vec![n as u8]
        } else {
            let bytes = (n as u64).to_be_bytes();
            let first = bytes.iter().position(|&b| b != 0).unwrap_or(8);
            let mut out = vec![0x80 | (bytes.len() - first) as u8];
            out.extend_from_slice(&bytes[first..]);
            out
        }
    }
    fn int(mut bytes: &[u8]) -> Vec<u8> {
        while bytes.len() > 1 && bytes[0] == 0 {
            bytes = &bytes[1..];
        }
        let mut out = vec![0x02];
        out.extend(len(bytes.len() + usize::from(bytes[0] & 0x80 != 0)));
        if bytes[0] & 0x80 != 0 {
            out.push(0x00);
        }
        out.extend_from_slice(bytes);
        out
    }
    fn seq(body: &[u8]) -> Vec<u8> {
        let mut out = vec![0x30];
        out.extend(len(body.len()));
        out.extend_from_slice(body);
        out
    }
    if n.is_empty() || e.is_empty() || n[0] == 0 || e[0] == 0 {
        return Err("invalid RSA modulus or exponent in JWKS".into());
    }
    let mut rsa = Vec::new();
    rsa.extend(int(n));
    rsa.extend(int(e));
    // ring's RSA_PKCS1_* algorithms take a DER-encoded PKCS#1 RSAPublicKey
    // (SEQUENCE { modulus INTEGER, publicExponent INTEGER }), not a SubjectPublicKeyInfo.
    Ok(seq(&rsa))
}

struct CachedKeys {
    url: String,
    fetched_at: Instant,
    keys: HashMap<String, Vec<u8>>,
}

static JWKS: std::sync::OnceLock<Mutex<Option<CachedKeys>>> = std::sync::OnceLock::new();

fn jwks_key(jwks_url: &str, kid: &str) -> Result<Vec<u8>, String> {
    let cell = JWKS.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    let fresh = guard
        .as_ref()
        .is_some_and(|c| c.url == jwks_url && c.fetched_at.elapsed().as_secs() < 300);
    if !fresh {
        let res = crate::services::shared_http_agent()
            .get(jwks_url)
            .call()
            .map_err(|e| format!("JWKS fetch failed: {e}"))?;
        let status = res.status().as_u16();
        let body: serde_json::Value = res
            .into_body()
            .read_json()
            .map_err(|e| format!("invalid JWKS JSON: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(format!("JWKS endpoint returned HTTP {status}"));
        }
        let mut keys = HashMap::new();
        for k in body["keys"].as_array().into_iter().flatten() {
            if k["kty"].as_str() != Some("RSA") {
                continue;
            }
            let Some((n, e)) = k["n"].as_str().zip(k["e"].as_str()) else {
                continue;
            };
            let spki = rsa_spki(&b64url(n)?, &b64url(e)?)?;
            if let Some(id) = k["kid"].as_str() {
                keys.insert(id.to_string(), spki);
            } else {
                keys.insert(String::new(), spki);
            }
        }
        *guard = Some(CachedKeys {
            url: jwks_url.to_string(),
            fetched_at: Instant::now(),
            keys,
        });
    }
    let cache = guard.as_ref().expect("just populated");
    cache
        .keys
        .get(kid)
        .or_else(|| cache.keys.get(""))
        .cloned()
        .ok_or_else(|| format!("no RSA key for kid `{kid}` in JWKS"))
}

/// `std.oidc.verify(token: Text, jwks_url: Text, issuer: Text, audience: Text) -> Result[Text, Text]`
fn verify(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 4 {
        return err("std.oidc.verify: expected token, jwks_url, issuer and audience");
    }
    let text = |v: &Value, field: &str| -> Result<String, RuntimeError> {
        match v {
            Value::Str(s) => Ok(s.to_string()),
            other => Err(RuntimeError::new(format!(
                "std.oidc.verify: {field} must be Text, found {}",
                other.type_name()
            ))),
        }
    };
    let token = text(&args[0], "token")?;
    let jwks_url = text(&args[1], "jwks_url")?;
    let issuer = text(&args[2], "issuer")?;
    let audience = text(&args[3], "audience")?;
    let bad = |m: String| Ok(Value::Err(Box::new(Value::str(m))));
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return bad("invalid JWT: expected three dot-separated segments".into());
    }
    let header: serde_json::Value = match b64url(parts[0])
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| format!("invalid JWT header: {e}")))
    {
        Ok(h) => h,
        Err(e) => return bad(e),
    };
    if header["alg"].as_str() != Some("RS256") {
        return bad("unsupported JWT alg: expected RS256".into());
    }
    let kid = header["kid"].as_str().unwrap_or("");
    let spki = match jwks_key(&jwks_url, kid) {
        Ok(k) => k,
        Err(e) => return bad(e),
    };
    let sig = match b64url(parts[2]) {
        Ok(s) => s,
        Err(e) => return bad(e),
    };
    let signing_input = format!("{}.{}", parts[0], parts[1]);
    if UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, &spki)
        .verify(signing_input.as_bytes(), &sig)
        .is_err()
    {
        return bad("JWT signature verification failed".into());
    }
    let claims: serde_json::Value = match b64url(parts[1])
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| format!("invalid JWT payload: {e}")))
    {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as f64)
        .unwrap_or(0.0);
    if claims["exp"].as_f64().is_none_or(|exp| exp <= now) {
        return bad("JWT expired or missing exp".into());
    }
    if claims["iss"].as_str() != Some(issuer.as_str()) {
        return bad("JWT issuer mismatch".into());
    }
    let aud_ok = match &claims["aud"] {
        serde_json::Value::String(a) => a == &audience,
        serde_json::Value::Array(a) => a.iter().any(|v| v.as_str() == Some(audience.as_str())),
        _ => false,
    };
    if !aud_ok {
        return bad("JWT audience mismatch".into());
    }
    Ok(Value::Ok(Box::new(Value::str(claims.to_string()))))
}

pub(crate) fn call(path: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    match path.rsplit("::").next().unwrap_or(path) {
        "verify" => verify(args),
        other => err(format!("std.oidc has no function `{other}`")),
    }
}

#[cfg(test)]
mod oidc_tests {
    use super::*;

    #[test]
    fn rejects_malformed_tokens_with_named_error() {
        let args = [
            Value::str("not-a-jwt"),
            Value::str("https://example.test/jwks"),
            Value::str("https://issuer.test"),
            Value::str("api"),
        ];
        let Value::Err(msg) = verify(&args).unwrap() else {
            panic!("expected Err")
        };
        assert!(msg.to_string().contains("three dot-separated segments"));
    }

    #[test]
    fn rsa_spki_produces_der_sequence() {
        let modulus = vec![0xcd; 256];
        let exponent = vec![0x01, 0x00, 0x01];
        let spki = rsa_spki(&modulus, &exponent).unwrap();
        assert_eq!(spki[0], 0x30); // SEQUENCE
        assert_eq!(&spki[1..3], &[0x82, 0x01]);
    }

    #[test]
    fn pkcs1_matches_cryptography_der() {
        let n_hex = "ca0d8911df4174e83a79f040a79103c4269613f6f063a5a73f18674d31af7fa39f4bfee366a9f8bfe286e537b3276272c697b445ec6e79e19dae2c28f4d09e7f64a7e50db4658e70cfb1a5fb8d9e0857b04488aeb36a3ad65a76267921abd100e9744bb17f1593efb55fe05991d54d0ca5b130cecaed99ff2736e6095482cfc998126e0e88255245dd5c8d55e8246aab8c6cc1027ef66f8820ededd5eb6abc1ed0a88f7f0e990385c86050dfa85160bf3390eceb1413991d98fa346db6cb90eb2cd508686c5d85afbc3896fba8c0304dcc5eb6c59d187ebcc0afa4a9f32d7263a2c16028014006e74bc916bc499d2d341ffd887088ad00b084346b9df7523f0b";
        let n: Vec<u8> = n_hex
            .as_bytes()
            .chunks(2)
            .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .collect();
        let e = vec![0x01, 0x00, 0x01];
        let want = "3082010a0282010100ca0d8911df4174e83a79f040a79103c4269613f6f063a5a73f18674d31af7fa39f4bfee366a9f8bfe286e537b3276272c697b445ec6e79e19dae2c28f4d09e7f64a7e50db4658e70cfb1a5fb8d9e0857b04488aeb36a3ad65a76267921abd100e9744bb17f1593efb55fe05991d54d0ca5b130cecaed99ff2736e6095482cfc998126e0e88255245dd5c8d55e8246aab8c6cc1027ef66f8820ededd5eb6abc1ed0a88f7f0e990385c86050dfa85160bf3390eceb1413991d98fa346db6cb90eb2cd508686c5d85afbc3896fba8c0304dcc5eb6c59d187ebcc0afa4a9f32d7263a2c16028014006e74bc916bc499d2d341ffd887088ad00b084346b9df7523f0b0203010001";
        let got = rsa_spki(&n, &e).unwrap();
        assert_eq!(
            got.iter().map(|b| format!("{:02x}", b)).collect::<String>(),
            want
        );
    }

    #[test]
    fn ring_verifies_cryptography_signed_jwt() {
        let Ok(token) = std::env::var("TELVAX_TEST_JWT") else {
            return;
        };
        let Ok(n_hex) = std::env::var("TELVAX_TEST_N") else {
            return;
        };
        let n: Vec<u8> = n_hex
            .as_bytes()
            .chunks(2)
            .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .collect();
        let spki = rsa_spki(&n, &[0x01, 0x00, 0x01]).unwrap();
        let parts: Vec<&str> = token.split('.').collect();
        let sig = b64url(parts[2]).unwrap();
        let input = format!("{}.{}", parts[0], parts[1]);
        let r = UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, &spki)
            .verify(input.as_bytes(), &sig);
        assert!(
            r.is_ok(),
            "ring rejected JWT: {r:?}, spki_len={}, sig_len={}",
            spki.len(),
            sig.len()
        );
    }
}
