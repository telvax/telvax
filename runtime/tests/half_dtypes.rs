//! RFC 0048 (#619): f16/bf16 storage, conversions, promotion and f32 accumulation.

use std::sync::Arc;

use telvax_runtime::{HalfKind, Interp, StructVal, TensorVal, Value};

fn load(program: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(program);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).unwrap()
}

fn tensor(i: &Interp, name: &str, args: Vec<Value>) -> Arc<TensorVal> {
    match i.call(name, args).unwrap() {
        Value::Tensor(t) => t,
        other => panic!("{name} returned {other:?}, expected a Tensor"),
    }
}

const PROMOTE: &str = r#"
fn add_f16_f16(a: Tensor[f16, 3], b: Tensor[f16, 3]) -> Tensor[f16, 3]:
    std.tensor.add(a, b)
fn add_bf16_bf16(a: Tensor[bf16, 3], b: Tensor[bf16, 3]) -> Tensor[bf16, 3]:
    std.tensor.add(a, b)
fn add_f16_bf16(a: Tensor[f16, 3], b: Tensor[bf16, 3]) -> Tensor[f32, 3]:
    std.tensor.add(a, b)
fn add_bf16_f16(a: Tensor[bf16, 3], b: Tensor[f16, 3]) -> Tensor[f32, 3]:
    std.tensor.add(a, b)
fn add_f16_f32(a: Tensor[f16, 3], b: Tensor[f32, 3]) -> Tensor[f32, 3]:
    std.tensor.add(a, b)
fn add_half_f64(a: Tensor[bf16, 3], b: Tensor[Float, 3]) -> Tensor[Float, 3]:
    std.tensor.add(a, b)
fn add_f64_half(a: Tensor[Float, 3], b: Tensor[f16, 3]) -> Tensor[Float, 3]:
    std.tensor.add(a, b)
fn add_f32_f32(a: Tensor[f32, 3], b: Tensor[f32, 3]) -> Tensor[f32, 3]:
    std.tensor.add(a, b)
fn add_f64_f64(a: Tensor[Float, 3], b: Tensor[Float, 3]) -> Tensor[Float, 3]:
    std.tensor.add(a, b)
fn from_f16(a: Tensor[f16, 3]) -> Tensor[f16, 3]:
    a
fn from_bf16(a: Tensor[bf16, 3]) -> Tensor[bf16, 3]:
    a
fn to16(x: Tensor[f32, 3]) -> Tensor[f16, 3]:
    std.tensor.to_f16(x)
fn tobf16(x: Tensor[f32, 3]) -> Tensor[bf16, 3]:
    std.tensor.to_bf16(x)
fn to32_h(x: Tensor[f16, 3]) -> Tensor[f32, 3]:
    std.tensor.to_f32(x)
fn to32_b(x: Tensor[bf16, 3]) -> Tensor[f32, 3]:
    std.tensor.to_f32(x)
fn to64_h(x: Tensor[f16, 3]) -> Tensor[Float, 3]:
    std.tensor.to_f64(x)
fn to64_b(x: Tensor[bf16, 3]) -> Tensor[Float, 3]:
    std.tensor.to_f64(x)
"#;

fn f32_tensor(xs: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(vec![xs.len()], xs)))
}

fn half_tensor(h: HalfKind, xs: Vec<f32>) -> Value {
    let shape = vec![xs.len()];
    Value::Tensor(Arc::new(match h {
        HalfKind::F16 => TensorVal::from_f16(shape, xs),
        HalfKind::BF16 => TensorVal::from_bf16(shape, xs),
    }))
}

#[test]
fn conversion_table_is_exact_and_rounds_ties_to_even() {
    let i = load(PROMOTE);
    // bf16 mantissa has 7 bits: 1.00390625 and 1.01171875 are exact ties.
    let xs = vec![0.5, 1.5, 3.0, 1.003_906_25, 1.011_718_75, f32::MAX, -0.0];
    let b = tensor(&i, "tobf16", vec![f32_tensor(xs.clone())]);
    assert_eq!(b.half, Some(HalfKind::BF16));
    let back = b.to_f64_vec();
    assert_eq!(back[0], 0.5);
    assert_eq!(back[1], 1.5);
    assert_eq!(back[2], 3.0);
    assert_eq!(back[3], 1.0, "tie to even (0x3f80)");
    assert_eq!(back[4], 1.015_625, "tie to even (0x3f82)");
    assert!(back[5].is_infinite() && back[5] > 0.0, "overflow to +inf");
    assert_eq!(back[6].to_bits(), (-0.0f64).to_bits(), "-0.0 preserved");

    let h = tensor(&i, "to16", vec![f32_tensor(xs.clone())]);
    assert_eq!(h.half, Some(HalfKind::F16));
    let hb = h.to_f64_vec();
    assert_eq!(hb[0], 0.5);
    assert!(hb[5].is_infinite() && hb[5] > 0.0);
    assert_eq!(hb[6].to_bits(), (-0.0f64).to_bits());

    // Widening f16/bf16 to f32 and f64 is exact.
    let vals = vec![0.25, -3.5, f32::from_bits(0x0001), 65504.0];
    for kind in [HalfKind::F16, HalfKind::BF16] {
        let Value::Tensor(t) = half_tensor(kind, vals.clone()) else {
            panic!("tensor")
        };
        let bits = t
            .array
            .as_any()
            .downcast_ref::<arrow::array::UInt16Array>()
            .unwrap();
        let exact: Vec<f32> = if kind == HalfKind::F16 {
            bits.values()
                .iter()
                .map(|x| f32::from(half::f16::from_bits(*x)))
                .collect()
        } else {
            bits.values()
                .iter()
                .map(|x| f32::from(half::bf16::from_bits(*x)))
                .collect()
        };
        let r32 = tensor(
            &i,
            if kind == HalfKind::F16 {
                "to32_h"
            } else {
                "to32_b"
            },
            vec![Value::Tensor(t.clone())],
        );
        assert_eq!(r32.f32_slice().unwrap(), exact.as_slice());
        let r64 = tensor(
            &i,
            if kind == HalfKind::F16 {
                "to64_h"
            } else {
                "to64_b"
            },
            vec![Value::Tensor(t)],
        );
        let want: Vec<f64> = exact.iter().map(|x| f64::from(*x)).collect();
        assert_eq!(r64.to_f64_vec(), want);
    }
}

#[test]
fn nan_and_inf_propagate() {
    let i = load(PROMOTE);
    let xs = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for name in ["to16", "tobf16"] {
        let t = tensor(&i, name, vec![f32_tensor(xs.clone())]);
        let out = t.to_f32_vec();
        assert!(out[0].is_nan());
        assert!(out[1].is_infinite() && out[1] > 0.0);
        assert!(out[2].is_infinite() && out[2] < 0.0);
    }
}

#[test]
fn promotion_table_matches_rfc48_and_exact_error() {
    let i = load(PROMOTE);
    let a = f32_tensor(vec![1.0, 2.0, 3.0]);
    let (f16, bf16) = (
        half_tensor(HalfKind::F16, vec![1.0, 2.0, 3.0]),
        half_tensor(HalfKind::BF16, vec![1.0, 2.0, 3.0]),
    );
    let f32 = a.clone();
    let f64 = Value::Tensor(Arc::new(TensorVal::from_f64(vec![3], vec![1.0, 2.0, 3.0])));
    for (name, x, y, want) in [
        ("add_f16_f16", f16.clone(), f16.clone(), Some(HalfKind::F16)),
        (
            "add_bf16_bf16",
            bf16.clone(),
            bf16.clone(),
            Some(HalfKind::BF16),
        ),
        ("add_f16_bf16", f16.clone(), bf16.clone(), None),
        ("add_bf16_f16", bf16.clone(), f16.clone(), None),
        ("add_f16_f32", f16.clone(), f32.clone(), None),
        ("add_half_f64", bf16.clone(), f64.clone(), None),
        ("add_f64_half", f64.clone(), f16.clone(), None),
        ("add_f32_f32", f32.clone(), f32.clone(), None),
        ("add_f64_f64", f64.clone(), f64.clone(), None),
    ] {
        let out = tensor(&i, name, vec![x, y]);
        assert_eq!(out.half, want, "{name}: half tag");
        if want.is_none() {
            let is_f64 = name.ends_with("f64")
                || name.starts_with("add_f64")
                || name.starts_with("add_half_f64");
            assert_eq!(
                out.dtype(),
                if is_f64 {
                    &arrow::datatypes::DataType::Float64
                } else {
                    &arrow::datatypes::DataType::Float32
                },
                "{name}: arrow dtype"
            );
        }
        let v = out.to_f64_vec();
        assert_eq!(v, vec![2.0, 4.0, 6.0], "{name}: values");
    }

    let bad = r#"fn f(a: Tensor[f16, 3], b: Tensor[bf16, 3]) -> Tensor[f16, 3]:
    std.tensor.add(a, b)
"#;
    let (ast, _) = telvax_parser::parse(bad);
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("expected `Tensor[f16, 3]`")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

const ACCUM: &str = r#"
fn sum_f32(x: Tensor[f32, N]) -> f32:
    std.tensor.sum(x)
fn sum_f16(x: Tensor[f16, N]) -> f16:
    std.tensor.sum(x)
fn sum_bf16(x: Tensor[bf16, N]) -> bf16:
    std.tensor.sum(x)
fn sum_f64(x: Tensor[Float, N]) -> Float:
    std.tensor.sum(x)
fn mean_f32(x: Tensor[f32, N]) -> f32:
    std.tensor.mean(x)
fn dot_f32(a: Tensor[f32, N], b: Tensor[f32, N]) -> f32:
    std.tensor.dot(a, b)
fn gemm_f32(a: Tensor[f32, 2, 400], b: Tensor[f32, 400, 1]) -> Tensor[f32, 2, 1]:
    std.tensor.matmul(a, b)
fn gemm_bf16(a: Tensor[bf16, 2, 400], b: Tensor[bf16, 400, 1]) -> Tensor[bf16, 2, 1]:
    std.tensor.matmul(a, b)
"#;

#[test]
fn f32_and_half_accumulation_follow_pairwise_128() {
    let i = load(ACCUM);
    // Cancellation-heavy: sequential f32 loses the small terms, pairwise-128 keeps them.
    let mut xs = vec![1.0e16f32, 1.0, -1.0, -1.0e16];
    xs.extend(std::iter::repeat_n(1.0e-1, 300));
    let scalar_f32: f32 = {
        let mut totals = Vec::new();
        for c in xs.chunks(128) {
            totals.push(c.iter().copied().fold(0.0f32, |a, b| a + b));
        }
        while totals.len() > 1 {
            let mut next = Vec::new();
            let mut k = 0;
            while k + 1 < totals.len() {
                next.push(totals[k] + totals[k + 1]);
                k += 2;
            }
            if k < totals.len() {
                next.push(totals[k]);
            }
            totals = next;
        }
        totals[0]
    };
    let expected = scalar_f32; // sum is rounded once to f32
    assert_eq!(
        i.call("sum_f32", vec![f32_tensor(xs.clone())])
            .unwrap()
            .to_string(),
        Value::Float(f64::from(expected)).to_string()
    );
    assert_eq!(
        i.call("mean_f32", vec![f32_tensor(xs.clone())])
            .unwrap()
            .to_string(),
        Value::Float(f64::from(expected / xs.len() as f32)).to_string()
    );
    assert_eq!(
        i.call(
            "dot_f32",
            vec![f32_tensor(xs.clone()), f32_tensor(vec![1.0; xs.len()])]
        )
        .unwrap()
        .to_string(),
        Value::Float(f64::from(expected)).to_string()
    );
    // The f64 accumulator gives a different result, proving f32 accumulation is in use.
    let f64_sum = i
        .call(
            "sum_f64",
            vec![Value::Tensor(Arc::new(TensorVal::from_f64(
                vec![xs.len()],
                xs.iter().map(|x| f64::from(*x)).collect(),
            )))],
        )
        .unwrap();
    assert_ne!(f64_sum.to_string(), f64::from(expected).to_string());

    // For half inputs use values representable in both f16 and bf16 (1e16 overflows f16 to inf).
    let mut hs = vec![10000.0f32, 1.0, -1.0, -10000.0];
    hs.extend(std::iter::repeat_n(0.1, 300));
    let ref_sum = |v: &[f32]| -> f32 {
        let mut totals: Vec<f32> = v
            .chunks(128)
            .map(|c| c.iter().copied().fold(0.0f32, |a, b| a + b))
            .collect();
        while totals.len() > 1 {
            let mut next = Vec::new();
            let mut k = 0;
            while k + 1 < totals.len() {
                next.push(totals[k] + totals[k + 1]);
                k += 2;
            }
            if k < totals.len() {
                next.push(totals[k]);
            }
            totals = next;
        }
        totals[0]
    };
    let half_sum = i
        .call("sum_f16", vec![half_tensor(HalfKind::F16, hs.clone())])
        .unwrap();
    let bf16_sum = i
        .call("sum_bf16", vec![half_tensor(HalfKind::BF16, hs.clone())])
        .unwrap();
    let want_f16 = f32::from(half::f16::from_f32(ref_sum(&hs)));
    let want_bf16 = f32::from(half::bf16::from_f32(ref_sum(&hs)));
    assert_eq!(
        half_sum.to_string(),
        Value::Float(f64::from(want_f16)).to_string()
    );
    assert_eq!(
        bf16_sum.to_string(),
        Value::Float(f64::from(want_bf16)).to_string()
    );

    // GEMM uses the same pairwise f32 accumulation over the K dimension.
    let aa = TensorVal::from_f32(vec![2, xs.len()], [xs.clone(), xs.clone()].concat());
    let bb = TensorVal::from_f32(vec![xs.len(), 1], vec![1.0; xs.len()]);
    let got = tensor(
        &i,
        "gemm_f32",
        vec![Value::Tensor(Arc::new(aa)), Value::Tensor(Arc::new(bb))],
    );
    assert_eq!(got.f32_slice().unwrap(), &[expected, expected]);
    let bbf = TensorVal::from_bf16(vec![hs.len(), 1], vec![1.0; hs.len()]);
    let aaf = TensorVal::from_bf16(vec![2, hs.len()], [hs.clone(), hs.clone()].concat());
    let got = tensor(
        &i,
        "gemm_bf16",
        vec![Value::Tensor(Arc::new(aaf)), Value::Tensor(Arc::new(bbf))],
    );
    assert_eq!(got.to_f32_vec(), vec![want_bf16, want_bf16]);
}

const MODEL: &str = r#"
type Params:
    w: Tensor[f16, 4]
    b: Tensor[bf16, 2]

fn roundtrip(p: Params, path: Text) -> Result[Params, Text]:
    std.model.save(p, path)?
    std.model.load(path)
"#;

#[test]
fn model_save_load_round_trips_half_tensors() {
    let i = load(MODEL);
    let path = std::env::temp_dir().join("telvax-half-model.safetensors");
    let w = half_tensor(HalfKind::F16, vec![0.5, -1.5, 3.0, 65504.0]);
    let b = half_tensor(HalfKind::BF16, vec![1.003_906_25, 1.011_718_75]);
    let params = Value::Struct(Arc::new(StructVal {
        name: "Params".into(),
        fields: vec![("w".into(), w.clone()), ("b".into(), b.clone())],
    }));
    let out = i
        .call(
            "roundtrip",
            vec![params, Value::str(path.to_str().unwrap())],
        )
        .unwrap();
    std::fs::remove_file(&path).ok();
    let Value::Ok(inner) = out else {
        panic!("expected Ok, got {out:?}")
    };
    let Value::Struct(s) = *inner else {
        panic!("expected struct, got {inner:?}")
    };
    assert_eq!(s.fields[0].1.to_string(), w.to_string());
    assert_eq!(s.fields[1].1.to_string(), b.to_string());
}
