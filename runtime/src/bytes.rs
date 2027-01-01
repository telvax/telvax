//! The functions behind `std.bytes`, `std.encoding` and `std.crypto`, on plain byte slices.

use sha2::{Digest, Sha256};

use crate::value::Value;

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Lower case hexadecimal, two digits for each byte.
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(char::from(b"0123456789abcdef"[usize::from(b >> 4)]));
        out.push(char::from(b"0123456789abcdef"[usize::from(b & 15)]));
    }
    out
}

/// Hexadecimal in either case, an even number of digits and nothing else.
pub fn hex_decode(text: &str) -> Result<Vec<u8>, String> {
    let digits = text.as_bytes();
    if digits.len() % 2 != 0 {
        return Err(format!(
            "`{}` has {} digit(s); hexadecimal needs an even number",
            shorten(text),
            digits.len()
        ));
    }
    let value = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    digits
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| match (value(pair[0]), value(pair[1])) {
            (Some(h), Some(l)) => Ok(h << 4 | l),
            _ => Err(format!(
                "`{}` is not hexadecimal: the digits at position {} are `{}`",
                shorten(text),
                i * 2,
                String::from_utf8_lossy(pair)
            )),
        })
        .collect()
}

/// Base64 with the standard alphabet and `=` padding (RFC 4648).
pub fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = u32::from(chunk[0]) << 16
            | u32::from(*chunk.get(1).unwrap_or(&0)) << 8
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(char::from(B64[((n >> (18 - 6 * k)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Base64 with the standard alphabet and the padding (RFC 4648); anything else, line breaks included, is an error.
pub fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    let data = text.as_bytes();
    if data.len() % 4 != 0 {
        return Err(format!(
            "`{}` is not base64: its length is {}, and it has to be a multiple of 4 (with `=` at the end)",
            shorten(text),
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(data.len() / 4 * 3);
    for (index, quad) in data.chunks(4).enumerate() {
        let last = (index + 1) * 4 == data.len();
        let pad = quad.iter().rev().take_while(|c| **c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err(format!("`{}` is not base64: misplaced `=`", shorten(text)));
        }
        let mut n = 0u32;
        for (k, c) in quad.iter().enumerate() {
            let v = if k >= 4 - pad {
                0
            } else {
                match B64.iter().position(|x| x == c) {
                    Some(p) => p as u32,
                    None => {
                        return Err(format!(
                            "`{}` is not base64: `{}` is not in the alphabet",
                            shorten(text),
                            char::from(*c)
                        ));
                    }
                }
            };
            n = n << 6 | v;
        }
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    Ok(out)
}

pub fn sha256(data: &[u8]) -> Vec<u8> {
    Sha256::digest(data).to_vec()
}

/// Rounds `x` to a compile-time-constant decimal scale (ties to even, NumPy `np.round` parity),
/// preserving non-finite values and `-0.0`. Identical to `round_decimals` with a precomputed scale.
#[inline]
pub(crate) fn round_with_scale(x: f64, scale: f64) -> f64 {
    let scaled = x * scale;
    if !x.is_finite() || !scaled.is_finite() {
        return x;
    }
    let rounded = scaled.round_ties_even() / scale;
    if rounded == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        rounded
    }
}

/// Fuses a compiled f64 map, its little-endian byte view and SHA-256 into one pass and one
/// contiguous byte allocation, with exact byte parity to `from_floats` + `sha256`.
pub(crate) fn sha256_floats(
    v: &Value,
    prog: Option<&crate::f64_expr::F64Program>,
) -> Result<Vec<u8>, String> {
    sha256_floats_impl(
        v,
        prog.and_then(crate::f64_expr::F64Program::round_scale),
        prog,
    )
}

/// As [`sha256_floats`], with the decimal scale precomputed at compile time.
pub(crate) fn sha256_floats_scaled(v: &Value, scale: Option<f64>) -> Result<Vec<u8>, String> {
    sha256_floats_impl(v, scale, None)
}

fn sha256_floats_impl(
    v: &Value,
    scale: Option<f64>,
    prog: Option<&crate::f64_expr::F64Program>,
) -> Result<Vec<u8>, String> {
    use crate::value::{Native, VecStorageRef};
    use arrow::array::{Float32Array, Float64Array};

    #[inline]
    fn push_plain(out: &mut Vec<u8>, xs: &[f64]) {
        out.reserve(xs.len() * 8);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }

    #[inline]
    fn push_rounded(out: &mut Vec<u8>, xs: &[f64], scale: f64) {
        out.reserve(xs.len() * 8);
        for &x in xs {
            let y = round_with_scale(x, scale);
            out.extend_from_slice(&y.to_le_bytes());
        }
    }

    fn push_mapped(
        out: &mut Vec<u8>,
        xs: &[f64],
        prog: &crate::f64_expr::F64Program,
    ) -> Result<(), String> {
        out.reserve(xs.len() * 8);
        for &x in xs {
            let y = prog.eval(x, 0).map_err(str::to_string)?;
            out.extend_from_slice(&y.to_le_bytes());
        }
        Ok(())
    }

    fn push_f64(
        out: &mut Vec<u8>,
        xs: &[f64],
        scale: Option<f64>,
        prog: Option<&crate::f64_expr::F64Program>,
    ) -> Result<(), String> {
        match (scale, prog) {
            (Some(s), _) => {
                push_rounded(out, xs, s);
                Ok(())
            }
            (None, Some(p)) => push_mapped(out, xs, p),
            (None, None) => {
                push_plain(out, xs);
                Ok(())
            }
        }
    }

    let mut out = Vec::new();
    match v {
        Value::Vec(vec) => {
            if vec.with_storage(|s| !matches!(s, VecStorageRef::Boxed(_))) {
                vec.with_storage(|s| match s {
                    VecStorageRef::F64(xs) | VecStorageRef::F64Rows { data: xs, .. } => {
                        push_f64(&mut out, xs, scale, prog)
                    }
                    VecStorageRef::I64(xs) => {
                        out.reserve(xs.len() * 8);
                        for &n in xs {
                            let x = n as f64;
                            let y = match (scale, prog) {
                                (Some(s), _) => round_with_scale(x, s),
                                (None, Some(p)) => p.eval(x, 0).map_err(str::to_string)?,
                                (None, None) => x,
                            };
                            out.extend_from_slice(&y.to_le_bytes());
                        }
                        Ok(())
                    }
                    VecStorageRef::I64Range { start, end } => {
                        out.reserve((end - start).max(0) as usize * 8);
                        for n in start..end {
                            let x = n as f64;
                            let y = match (scale, prog) {
                                (Some(s), _) => round_with_scale(x, s),
                                (None, Some(p)) => p.eval(x, 0).map_err(str::to_string)?,
                                (None, None) => x,
                            };
                            out.extend_from_slice(&y.to_le_bytes());
                        }
                        Ok(())
                    }
                    VecStorageRef::Boxed(_) | VecStorageRef::RowView(_) => unreachable!(),
                })?;
                return Ok(sha256(&out));
            }
        }
        Value::Tensor(t) => {
            if t.array.null_count() != 0 {
                return Err("from_floats cannot hash a tensor with nulls".to_string());
            }
            match t.array.data_type() {
                arrow::datatypes::DataType::Float64 => {
                    let a = t
                        .array
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .expect("Float64 array");
                    push_f64(&mut out, a.values(), scale, prog)?;
                    return Ok(sha256(&out));
                }
                arrow::datatypes::DataType::Float32 => {
                    let a = t
                        .array
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .expect("Float32 array");
                    out.reserve(a.len() * 8);
                    for &x in a.values() {
                        let x = f64::from(x);
                        let y = match (scale, prog) {
                            (Some(s), _) => round_with_scale(x, s),
                            (None, Some(p)) => p.eval(x, 0).map_err(str::to_string)?,
                            (None, None) => x,
                        };
                        out.extend_from_slice(&y.to_le_bytes());
                    }
                    return Ok(sha256(&out));
                }
                arrow::datatypes::DataType::UInt16 if t.half.is_some() => {
                    let xs = t.to_f64_vec();
                    push_f64(&mut out, &xs, scale, prog)?;
                    return Ok(sha256(&out));
                }
                other => {
                    return Err(format!(
                        "from_floats needs a tensor of f64, f32, f16 or bf16, found {other}"
                    ));
                }
            }
        }
        Value::Native(Native::Bytes(_)) => {
            return Err("from_floats needs Float values, found Bytes".to_string());
        }
        _ => {}
    }
    // Fallback for boxed lists and scalars: honour `from_floats` validation and map semantics.
    let bytes = from_floats(v)?;
    if scale.is_some() || prog.is_some() {
        let xs: Vec<f64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        push_f64(&mut out, &xs, scale, prog)?;
        Ok(sha256(&out))
    } else {
        Ok(sha256(&bytes))
    }
}

/// Round a float to `decimals` decimal places with ties to even (NumPy's `np.round`).
/// Non-finite values and `-0.0` keep their sign and bit pattern.
pub fn round_decimals(x: f64, decimals: i64) -> f64 {
    if !x.is_finite() || !(0..=15).contains(&decimals) {
        return x;
    }
    let scale = 10f64.powi(decimals as i32);
    let scaled = x * scale;
    if !scaled.is_finite() {
        return x;
    }
    let rounded = scaled.round_ties_even() / scale;
    if rounded == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        rounded
    }
}

/// The little-endian IEEE-754 float64 bytes of a numeric buffer, flattened in row-major order.
///
/// Accepts a `Float`, a `List[Float]`, a nested `List[List[Float]]` (or deeper), and a `Tensor`
/// of `f64` or `f32` backed by Arrow. A `Tensor[f64, ...]` reads its Arrow buffer directly with no
/// per-element `Value` boxing; `f32` tensors and `f32` lists are widened to `f64`. Finite values,
/// `-0.0`, infinities and NaN keep their bit patterns (`-0.0` is `00 00 00 00 00 00 00 80`).
/// Nulls, integers, text and other element types are errors: the byte view is strictly float64.
pub fn from_floats(v: &crate::value::Value) -> Result<Vec<u8>, String> {
    use crate::value::{Native, Value};
    use arrow::array::{Float32Array, Float64Array};

    fn push_value(v: &Value, out: &mut Vec<u8>) -> Result<(), String> {
        match v {
            Value::Float(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::Vec(items) => {
                for item in items.snapshot().iter() {
                    push_value(item, out)?;
                }
            }
            other => {
                return Err(format!(
                    "from_floats needs Float values, found {}",
                    other.type_name()
                ));
            }
        }
        Ok(())
    }

    if let Some(res) = crate::vec_kernel::try_from_floats(v) {
        return res;
    }
    let mut out = Vec::new();
    match v {
        Value::Tensor(t) => {
            if t.array.null_count() != 0 {
                return Err("from_floats cannot hash a tensor with nulls".to_string());
            }
            match t.array.data_type() {
                arrow::datatypes::DataType::Float64 => {
                    let a = t
                        .array
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .expect("Float64 array");
                    out.reserve(a.len() * 8);
                    for x in a.values() {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                arrow::datatypes::DataType::Float32 => {
                    let a = t
                        .array
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .expect("Float32 array");
                    out.reserve(a.len() * 8);
                    for x in a.values() {
                        out.extend_from_slice(&f64::from(*x).to_le_bytes());
                    }
                }
                arrow::datatypes::DataType::UInt16 if t.half.is_some() => {
                    out.reserve(t.len() * 8);
                    for x in t.to_f64_vec() {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                other => {
                    return Err(format!(
                        "from_floats needs a tensor of f64, f32, f16 or bf16, found {other}"
                    ));
                }
            }
        }
        Value::Native(Native::Bytes(_)) => {
            return Err("from_floats needs Float values, found Bytes".to_string());
        }
        other => push_value(other, &mut out)?,
    }
    Ok(out)
}

/// HMAC-SHA256 (RFC 2104): a key longer than the 64-byte block is hashed first.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..32].copy_from_slice(&sha256(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Sha256::new();
    inner.update(block.map(|b| b ^ 0x36));
    inner.update(data);
    let mut outer = Sha256::new();
    outer.update(block.map(|b| b ^ 0x5c));
    outer.update(inner.finalize());
    outer.finalize().to_vec()
}

/// The start of a text for an error message.
fn shorten(text: &str) -> String {
    if text.chars().count() > 24 {
        format!("{}…", text.chars().take(23).collect::<String>())
    } else {
        text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_and_names_the_bad_digits() {
        assert_eq!(hex_encode(&[0, 255, 16, 171]), "00ff10ab");
        assert_eq!(hex_decode("00FF10aB").unwrap(), [0, 255, 16, 171]);
        assert_eq!(hex_decode("").unwrap(), Vec::<u8>::new());
        assert!(hex_decode("abc").unwrap_err().contains("even number"));
        let e = hex_decode("00zz").unwrap_err();
        assert!(e.contains("position 2") && e.contains("`zz`"), "{e}");
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(hex_decode(&hex_encode(&all)).unwrap(), all);
    }

    /// The test vectors of RFC 4648, section 10.
    #[test]
    fn base64_matches_the_rfc_vectors_and_refuses_the_rest() {
        for (plain, coded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64_encode(plain.as_bytes()), coded);
            assert_eq!(base64_decode(coded).unwrap(), plain.as_bytes());
        }
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(base64_decode(&base64_encode(&all)).unwrap(), all);
        assert_eq!(base64_encode(&[0xfb, 0xff]), "+/8=");
        for bad in ["Zg", "Z===", "Zg=a", "Zm9v\n", "Zm 9", "Zm9=Zm9v", "Zm-v"] {
            assert!(base64_decode(bad).is_err(), "{bad:?} should not decode");
        }
    }

    /// `from_floats` matches NumPy's `array.astype("<f8").tobytes()` byte for byte, including
    /// signed zero, infinities, NaN payloads and row-major flattening of nested lists.
    #[test]
    fn from_floats_compact_f64_buffers_keep_exact_bits() {
        let vals = vec![
            0.0f64,
            -0.0,
            1.5,
            -2.25,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_1234),
            f64::from_bits(0xfff8_0000_0000_4321),
        ];
        let expected: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(
            from_floats(&crate::value::Value::f64_vec(vals.clone())).unwrap(),
            expected
        );
        assert_eq!(
            from_floats(&crate::value::Value::f64_rows(vals, 2)).unwrap(),
            expected
        );
    }

    #[test]
    fn from_floats_matches_ieee_754_little_endian_bytes() {
        let vals = [
            0.0f64,
            -0.0,
            1.5,
            -2.25,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_1234),
        ];
        let expected: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v = crate::value::Value::vec(
            vals.iter()
                .copied()
                .map(crate::value::Value::Float)
                .collect(),
        );
        assert_eq!(from_floats(&v).unwrap(), expected);
        assert!(
            from_floats(&crate::value::Value::vec(Vec::new()))
                .unwrap()
                .is_empty()
        );
        // Nested lists flatten in row-major order.
        let matrix = crate::value::Value::vec(vec![
            crate::value::Value::vec(vec![
                crate::value::Value::Float(1.0),
                crate::value::Value::Float(2.0),
            ]),
            crate::value::Value::vec(vec![
                crate::value::Value::Float(3.0),
                crate::value::Value::Float(4.0),
            ]),
        ]);
        let flat: Vec<u8> = [1.0f64, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(from_floats(&matrix).unwrap(), flat);
        // Arrow-backed tensors read the buffer directly.
        let t = crate::value::Value::Tensor(std::sync::Arc::new(
            crate::value::TensorVal::from_f64(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        ));
        assert_eq!(from_floats(&t).unwrap(), flat);
        let t32 = crate::value::Value::Tensor(std::sync::Arc::new(
            crate::value::TensorVal::from_f32(vec![2], vec![1.0f32, -0.5]),
        ));
        let flat32: Vec<u8> = [1.0f64, -0.5]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(from_floats(&t32).unwrap(), flat32);
        // Non-float inputs and nulls are refused.
        assert!(from_floats(&crate::value::Value::vec(vec![crate::value::Value::Int(1)])).is_err());
        assert!(from_floats(&crate::value::Value::str("hi")).is_err());
        let with_null = crate::value::Value::Tensor(std::sync::Arc::new(crate::value::TensorVal {
            shape: vec![2],
            array: std::sync::Arc::new(arrow::array::Float64Array::from(vec![Some(1.0), None])),
            half: None,
        }));
        assert!(from_floats(&with_null).is_err());
    }

    /// Round-to-decimals uses ties-to-even and keeps signed zero (NumPy `np.round`).
    #[test]
    fn round_decimals_matches_numpy() {
        assert_eq!(round_decimals(0.1234567895, 9), 0.12345679);
        assert_eq!(round_decimals(0.1234567885, 9), 0.123456788);
        assert_eq!(round_decimals(-0.0000000001, 9), -0.0);
        assert!(round_decimals(-0.0000000001, 9).is_sign_negative());
        assert_eq!(round_decimals(f64::INFINITY, 9), f64::INFINITY);
        assert!(round_decimals(f64::NAN, 9).is_nan());
    }

    /// FIPS 180-2 examples.
    #[test]
    fn sha256_matches_the_known_digests() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    /// RFC 4231, test cases 1, 2 and 6 (a key longer than the block).
    #[test]
    fn hmac_sha256_matches_rfc_4231() {
        assert_eq!(
            hex_encode(&hmac_sha256(&[0x0b; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            hex_encode(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            hex_encode(&hmac_sha256(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }
}
