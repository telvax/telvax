//! RFC 0048 (#620): broadcasting, axis reductions, norm/activation ops, batched GEMM, decoding.

use std::sync::Arc;

use telvax_runtime::{HalfKind, Interp, TensorVal, Value};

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

fn check_err(program: &str, fn_name: &str, args: Vec<Value>, want: &str) {
    let i = load(program);
    let e = i.call(fn_name, args).unwrap_err();
    assert!(
        e.message.contains(want),
        "expected `{want}`, got `{}`",
        e.message
    );
}

fn t_f32(shape: Vec<usize>, data: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(shape, data)))
}

fn t_bool(shape: Vec<usize>, data: Vec<bool>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_bool(shape, data)))
}

fn out_tensor(v: Value) -> Arc<TensorVal> {
    match v {
        Value::Tensor(t) => t,
        other => panic!("expected Tensor, got {other:?}"),
    }
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        assert!(
            d <= tol + tol * y.abs(),
            "{what}[{i}]: got {x}, want {y} (diff {d}, tol {tol})"
        );
    }
}

const OPS: &str = r#"
fn add2(a: Tensor[f32, N, D], b: Tensor[f32, N, D]) -> Tensor[f32, N, D]:
    std.tensor.add(a, b)
fn mul2(a: Tensor[f32, N, D], b: Tensor[f32, N, D]) -> Tensor[f32, N, D]:
    std.tensor.mul(a, b)
fn sum0(x: Tensor[f32, N]) -> f32:
    std.tensor.sum(x)
fn sum_axis(x: Tensor[f32, R, C], axis: Int, keepdims: Bool) -> Tensor[f32, R, C]:
    std.tensor.sum(x, axis, keepdims)
fn mean_axis(x: Tensor[f32, R, C], axis: Int, keepdims: Bool) -> Tensor[f32, R, C]:
    std.tensor.mean(x, axis, keepdims)
fn max_axis(x: Tensor[f32, R, C], axis: Int, keepdims: Bool) -> Tensor[f32, R, C]:
    std.tensor.max(x, axis, keepdims)
fn argmax_axis(x: Tensor[f32, R, C], axis: Int, keepdims: Bool) -> Tensor[i64, R, C]:
    std.tensor.argmax(x, axis, keepdims)
fn argmax0(x: Tensor[f32, N]) -> u64:
    std.tensor.argmax(x)
fn silu(x: Tensor[f32, N]) -> Tensor[f32, N]:
    std.tensor.silu(x)
fn gelu(x: Tensor[f32, N], approx: Bool) -> Tensor[f32, N]:
    std.tensor.gelu(x, approx)
fn sin(x: Tensor[f32, N]) -> Tensor[f32, N]:
    std.tensor.sin(x)
fn cos(x: Tensor[f32, N]) -> Tensor[f32, N]:
    std.tensor.cos(x)
fn rms(x: Tensor[f32, N, D], eps: Float, axis: Int, w: Tensor[f32, D]) -> Tensor[f32, N, D]:
    std.tensor.rms_norm(x, eps, axis, w)
fn ln(x: Tensor[f32, N, D], eps: Float, axis: Int, w: Tensor[f32, D], b: Tensor[f32, D]) -> Tensor[f32, N, D]:
    std.tensor.layer_norm(x, eps, axis, w, b)
fn sm(x: Tensor[f32, N, D], mask: Tensor[Bool, N, D]) -> Tensor[f32, N, D]:
    std.tensor.softmax(x, -1, mask)
fn fill(x: Tensor[f32, N, D], mask: Tensor[Bool, D], v: Float) -> Tensor[f32, N, D]:
    std.tensor.masked_fill(x, mask, v)
fn causal(r: Int, c: Int, off: Int) -> Tensor[Bool, r, c]:
    std.tensor.causal_mask(r, c, off)
fn cat(a: Tensor[f32, R, C], b: Tensor[f32, R, C], axis: Int) -> Tensor[f32, R, R]:
    let xs: List[Tensor[f32, R, C]] = [a, b]
    std.tensor.concat(xs, axis)
fn mm(a: Tensor[f32, B, M, K], b: Tensor[f32, B, K, N]) -> Tensor[f32, B, M, N]:
    std.tensor.matmul(a, b)
fn mm_batch(a: Tensor[f32, 2, 1, 4, 8], b: Tensor[f32, 3, 8, 6]) -> Tensor[f32, 2, 3, 4, 6]:
    std.tensor.matmul(a, b)
fn mm_vec(a: Tensor[f32, 2, 3], b: Tensor[f32, 3]) -> Tensor[f32, 2]:
    std.tensor.matmul(a, b)
fn tp(x: Tensor[f32, A, B, C], d0: Int, d1: Int) -> Tensor[f32, A, B, C]:
    std.tensor.transpose(x, d0, d1)
fn topk(x: Tensor[f32, N], k: Int) -> (Tensor[i64, k], Tensor[f32, k]):
    std.tensor.top_k(x, k)
fn draw(x: Tensor[f32, N], seed: Int, temp: Float, tp: Float, tk: Int) -> Int:
    let g = std.random.Generator.new(seed)
    std.tensor.sample(x, g, temp, tp, tk)
"#;

fn pairwise_sum_f32(xs: &[f32]) -> f32 {
    if xs.len() <= 128 {
        return xs.iter().copied().fold(0.0f32, |a, b| a + b);
    }
    let mut totals: Vec<f32> = xs
        .chunks(128)
        .map(|c| c.iter().copied().fold(0.0f32, |a, b| a + b))
        .collect();
    while totals.len() > 1 {
        let mut next = Vec::new();
        let mut i = 0;
        while i + 1 < totals.len() {
            next.push(totals[i] + totals[i + 1]);
            i += 2;
        }
        if i < totals.len() {
            next.push(totals[i]);
        }
        totals = next;
    }
    totals[0]
}

#[test]
fn broadcasting_matches_expanded_f32_reference() {
    let i = load(OPS);
    // [B,T,C] + [C]
    let x: Vec<f32> = (0..24).map(|k| (k as f32) * 0.25).collect();
    let c = vec![1.0f32, 2.0, 3.0, 4.0];
    let want: Vec<f32> = x.iter().enumerate().map(|(k, v)| v + c[k % 4]).collect();
    let got = out_tensor(
        i.call(
            "add2",
            vec![t_f32(vec![2, 3, 4], x), t_f32(vec![4], c.clone())],
        )
        .unwrap(),
    );
    assert_eq!(got.shape, vec![2, 3, 4]);
    assert_close(got.f32_slice().unwrap(), &want, 1e-6, "bc [2,3,4]+[4]");

    // [B,H,T,S] + [B,1,1,S] via mul
    let a: Vec<f32> = (0..24).map(|k| 1.0 + (k as f32) * 0.1).collect();
    let b = vec![1.0f32, 0.5, 2.0, -1.0]; // broadcast over last axis as [1,1,4]
    let want: Vec<f32> = a.iter().enumerate().map(|(k, v)| v * b[k % 4]).collect();
    let got = out_tensor(
        i.call("mul2", vec![t_f32(vec![2, 3, 4], a), t_f32(vec![4], b)])
            .unwrap(),
    );
    assert_close(got.f32_slice().unwrap(), &want, 1e-6, "bc mul");

    // Half-precision broadcasting: [2,1,4,8] + [4,8] -> f32 result from f16 + bf16
    let prog = r#"
fn mixed(a: Tensor[f16, 2, 1, 4, 8], b: Tensor[bf16, 4, 8]) -> Tensor[f32, 2, 1, 4, 8]:
    std.tensor.add(a, b)
"#;
    let i = load(prog);
    let a = half_tensor(
        HalfKind::F16,
        vec![2, 1, 4, 8],
        (0..64).map(|k| k as f32 * 0.5).collect(),
    );
    let b = half_tensor(
        HalfKind::BF16,
        vec![4, 8],
        (0..32).map(|k| k as f32 * 0.25).collect(),
    );
    let got = out_tensor(i.call("mixed", vec![a, b]).unwrap());
    assert_eq!(got.shape, vec![2, 1, 4, 8]);
    let data = got.f32_slice().unwrap();
    for b0 in 0..2 {
        for t in 0..4 {
            for c in 0..8 {
                let idx = b0 * 32 + t * 8 + c;
                let want = half::f16::from_f32((b0 * 32 + t * 8 + c) as f32 * 0.5).to_f32()
                    + half::bf16::from_f32((t * 8 + c) as f32 * 0.25).to_f32();
                assert!(
                    (data[idx] - want).abs() < 1e-6,
                    "mixed[{idx}] {} vs {want}",
                    data[idx]
                );
            }
        }
    }
    // RFC section 3's [2,1,4,8] + [3,8] is not NumPy-broadcastable: 4 vs 3 at axis 2.
    let non_bc = r#"
fn bad(a: Tensor[f32, 2, 1, 4, 8], b: Tensor[f32, 3, 8]) -> Tensor[f32, 2, 1, 4, 8]:
    std.tensor.add(a, b)
"#;
    let (ast, _) = telvax_parser::parse(non_bc);
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.iter().any(|d| {
        d.message
            .contains("cannot broadcast shapes [2, 1, 4, 8] and [3, 8] at axis 2")
    }));
}

fn half_tensor(kind: HalfKind, shape: Vec<usize>, data: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(match kind {
        HalfKind::F16 => TensorVal::from_f16(shape, data),
        HalfKind::BF16 => TensorVal::from_bf16(shape, data),
    }))
}

#[test]
fn shape_errors_name_axis_and_function() {
    let prog = r#"
fn bad_bc(a: Tensor[f32, 2, 3, 4], b: Tensor[f32, 2, 5, 4]) -> Tensor[f32, 2, 3, 4]:
    std.tensor.add(a, b)
"#;
    let (ast, _) = telvax_parser::parse(prog);
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.iter().any(|d| d
            .message
            .contains("std.tensor.add: cannot broadcast shapes [2, 3, 4] and [2, 5, 4] at axis 1")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check_err(
        OPS,
        "add2",
        vec![
            t_f32(vec![2, 3], vec![0.0; 6]),
            t_f32(vec![2, 4], vec![0.0; 8]),
        ],
        "std.tensor.add: cannot broadcast shapes [2, 3] and [2, 4] at axis 1",
    );
}

#[test]
fn axis_reductions_and_backward_compatible_forms() {
    let i = load(OPS);
    // [2,3] positive and negative axes, keepdims true/false
    let x: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let v = t_f32(vec![2, 3], x.clone());
    // keepdims=true returns [2,1]/[1,3]
    let got = out_tensor(
        i.call(
            "sum_axis",
            vec![v.clone(), Value::Int(1), Value::Bool(true)],
        )
        .unwrap(),
    );
    assert_eq!(got.shape, vec![2, 1]);
    assert_close(
        got.f32_slice().unwrap(),
        &[6.0, 15.0],
        1e-6,
        "sum axis=1 keepdims",
    );
    let got = out_tensor(
        i.call(
            "sum_axis",
            vec![v.clone(), Value::Int(-2), Value::Bool(false)],
        )
        .unwrap(),
    );
    assert_eq!(got.shape, vec![3]);
    assert_close(
        got.f32_slice().unwrap(),
        &[5.0, 7.0, 9.0],
        1e-6,
        "sum axis=-2",
    );
    let got = out_tensor(
        i.call(
            "mean_axis",
            vec![v.clone(), Value::Int(0), Value::Bool(false)],
        )
        .unwrap(),
    );
    assert_close(
        got.f32_slice().unwrap(),
        &[2.5, 3.5, 4.5],
        1e-6,
        "mean axis=0",
    );
    let got = out_tensor(
        i.call(
            "max_axis",
            vec![v.clone(), Value::Int(1), Value::Bool(false)],
        )
        .unwrap(),
    );
    assert_close(got.f32_slice().unwrap(), &[3.0, 6.0], 1e-6, "max axis=1");
    let got = out_tensor(
        i.call(
            "argmax_axis",
            vec![v.clone(), Value::Int(1), Value::Bool(false)],
        )
        .unwrap(),
    );
    assert_eq!(
        got.array
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .values(),
        &[2, 2]
    );
    // 1-arg forms
    assert_eq!(
        i.call("sum0", vec![t_f32(vec![6], x.clone())])
            .unwrap()
            .to_string(),
        Value::Float(f64::from(pairwise_sum_f32(&x))).to_string()
    );
    assert_eq!(
        i.call("argmax0", vec![t_f32(vec![6], x)])
            .unwrap()
            .to_string(),
        Value::Int(5).to_string()
    );
    // Pairwise-128 order on a cancellation-heavy f32 vector
    let mut cancel = vec![1.0e16f32, 1.0, -1.0, -1.0e16];
    cancel.extend(std::iter::repeat_n(0.1, 300));
    let want = pairwise_sum_f32(&cancel);
    assert_eq!(
        i.call("sum0", vec![t_f32(vec![cancel.len()], cancel)])
            .unwrap()
            .to_string(),
        Value::Float(f64::from(want)).to_string()
    );
    let bad = r#"
fn bad(x: Tensor[f32, 3, 4]) -> Tensor[f32, 3]:
    std.tensor.sum(x, 2)
"#;
    let (ast, _) = telvax_parser::parse(bad);
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.iter().any(|d| d
            .message
            .contains("std.tensor.sum: axis 2 is out of range for rank 2")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

#[test]
fn activations_and_norms_match_f32_reference() {
    let i = load(OPS);
    let x: Vec<f32> = vec![-2.0, -0.5, 0.0, 0.5, 1.0, 2.0];
    let v = t_f32(vec![6], x.clone());
    let sig = |z: f32| {
        if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            z.exp() / (1.0 + z.exp())
        }
    };
    let want_silu: Vec<f32> = x.iter().map(|z| z * sig(*z)).collect();
    assert_close(
        out_tensor(i.call("silu", vec![v.clone()]).unwrap())
            .f32_slice()
            .unwrap(),
        &want_silu,
        1e-5,
        "silu",
    );
    let want_gelu_t: Vec<f32> = x
        .iter()
        .map(|z| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044_715 * z * z * z)).tanh()))
        .collect();
    assert_close(
        out_tensor(i.call("gelu", vec![v.clone(), Value::Bool(true)]).unwrap())
            .f32_slice()
            .unwrap(),
        &want_gelu_t,
        1e-5,
        "gelu approximate",
    );
    let erf = |z: f64| {
        let s = if z < 0.0 { -1.0 } else { 1.0 };
        let z = z.abs();
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t;
        s * (1.0 - p * (-z * z).exp())
    };
    let want_gelu_e: Vec<f32> = x
        .iter()
        .map(|z| {
            (0.5 * f64::from(*z) * (1.0 + erf(f64::from(*z) / std::f64::consts::SQRT_2))) as f32
        })
        .collect();
    assert_close(
        out_tensor(i.call("gelu", vec![v.clone(), Value::Bool(false)]).unwrap())
            .f32_slice()
            .unwrap(),
        &want_gelu_e,
        2e-5,
        "gelu exact",
    );
    assert_close(
        out_tensor(i.call("sin", vec![v.clone()]).unwrap())
            .f32_slice()
            .unwrap(),
        &x.iter().map(|z| z.sin()).collect::<Vec<_>>(),
        1e-5,
        "sin",
    );
    assert_close(
        out_tensor(i.call("cos", vec![v]).unwrap())
            .f32_slice()
            .unwrap(),
        &x.iter().map(|z| z.cos()).collect::<Vec<_>>(),
        1e-5,
        "cos",
    );

    // rms_norm and layer_norm on [2,3]
    let m: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = vec![1.0f32, 0.5, 2.0];
    let b = vec![0.1f32, -0.2, 0.3];
    let eps = 1e-6f32;
    let mut want_rms = Vec::new();
    for row in 0..2 {
        let vals = &m[row * 3..(row + 1) * 3];
        let ss: f32 = vals.iter().map(|v| v * v).fold(0.0f32, |a, c| a + c);
        let rms = (ss / 3.0 + eps).sqrt();
        for j in 0..3 {
            want_rms.push(vals[j] / rms * w[j]);
        }
    }
    assert_close(
        out_tensor(
            i.call(
                "rms",
                vec![
                    t_f32(vec![2, 3], m.clone()),
                    Value::Float(eps as f64),
                    Value::Int(-1),
                    t_f32(vec![3], w.clone()),
                ],
            )
            .unwrap(),
        )
        .f32_slice()
        .unwrap(),
        &want_rms,
        1e-5,
        "rms_norm",
    );
    let mut want_ln = Vec::new();
    for row in 0..2 {
        let vals = &m[row * 3..(row + 1) * 3];
        let mean: f32 = vals.iter().copied().fold(0.0f32, |a, c| a + c) / 3.0;
        let var: f32 = vals
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .fold(0.0f32, |a, c| a + c)
            / 3.0;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..3 {
            want_ln.push((vals[j] - mean) * inv * w[j] + b[j]);
        }
    }
    assert_close(
        out_tensor(
            i.call(
                "ln",
                vec![
                    t_f32(vec![2, 3], m),
                    Value::Float(eps as f64),
                    Value::Int(-1),
                    t_f32(vec![3], w),
                    t_f32(vec![3], b),
                ],
            )
            .unwrap(),
        )
        .f32_slice()
        .unwrap(),
        &want_ln,
        1e-5,
        "layer_norm",
    );
}

#[test]
fn softmax_masked_fill_causal_mask_and_concat() {
    let i = load(OPS);
    let x = vec![1.0f32, 2.0, 3.0, 0.0, 1.0, 2.0];
    let mk = vec![false, false, true, false, true, false];
    let got = out_tensor(
        i.call(
            "sm",
            vec![t_f32(vec![2, 3], x.clone()), t_bool(vec![2, 3], mk.clone())],
        )
        .unwrap(),
    );
    let sm = got.f32_slice().unwrap();
    let sum0: f32 = sm[0] + sm[1];
    let sum1: f32 = sm[3] + sm[5];
    assert!(
        (sum0 - 1.0).abs() < 1e-6 && sm[2] == 0.0,
        "masked softmax row 0: {sm:?}"
    );
    assert!(
        (sum1 - 1.0).abs() < 1e-6 && sm[4] == 0.0,
        "masked softmax row 1: {sm:?}"
    );
    assert!((sm[0] / sm[1] - (-1.0f32).exp()).abs() < 1e-5, "sm={sm:?}");

    let cm = out_tensor(
        i.call("causal", vec![Value::Int(3), Value::Int(4), Value::Int(0)])
            .unwrap(),
    );
    assert_eq!(
        cm.bool_vec(),
        vec![
            false, true, true, true, false, false, true, true, false, false, false, true,
        ]
    );
    let filled = out_tensor(
        i.call(
            "fill",
            vec![
                t_f32(vec![2, 3], x),
                t_bool(vec![3], vec![false, true, false]),
                Value::Float(-1e9),
            ],
        )
        .unwrap(),
    );
    assert_eq!(
        filled.f32_slice().unwrap(),
        &[1.0, -1e9, 3.0, 0.0, -1e9, 2.0]
    );

    let a = t_f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = t_f32(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    let cat1 = out_tensor(
        i.call("cat", vec![a.clone(), b.clone(), Value::Int(0)])
            .unwrap(),
    );
    assert_eq!(cat1.shape, vec![4, 2]);
    assert_eq!(
        cat1.f32_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
    let cat0 = out_tensor(i.call("cat", vec![a, b, Value::Int(-1)]).unwrap());
    assert_eq!(cat0.shape, vec![2, 4]);
    assert_eq!(
        cat0.f32_slice().unwrap(),
        &[1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]
    );
}

#[test]
fn batched_gemm_matches_reference_and_reports_errors() {
    let i = load(OPS);
    // [2,1,4,8] x [3,8,6] -> [2,3,4,6]
    let a: Vec<f32> = (0..64).map(|k| (k as f32) * 0.05 - 1.0).collect();
    let b: Vec<f32> = (0..144).map(|k| (k as f32) * 0.03 - 2.0).collect();
    let got = out_tensor(
        i.call(
            "mm_batch",
            vec![
                t_f32(vec![2, 1, 4, 8], a.clone()),
                t_f32(vec![3, 8, 6], b.clone()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(got.shape, vec![2, 3, 4, 6]);
    let g = got.f32_slice().unwrap();
    for b0 in 0..2 {
        for h in 0..3 {
            for m in 0..4 {
                for n in 0..6 {
                    let mut terms = Vec::with_capacity(8);
                    for k in 0..8 {
                        terms.push(a[b0 * 32 + m * 8 + k] * b[h * 48 + k * 6 + n]);
                    }
                    let want = pairwise_sum_f32(&terms);
                    let idx = ((b0 * 3 + h) * 4 + m) * 6 + n;
                    assert!(
                        (g[idx] - want).abs() < 1e-4,
                        "gemm[{idx}] {} vs {want}",
                        g[idx]
                    );
                }
            }
        }
    }
    // Rank-1 right operand [2,3] x [3] -> [2]
    let got = out_tensor(
        i.call(
            "mm_vec",
            vec![
                t_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                t_f32(vec![3], vec![1.0, 0.5, -1.0]),
            ],
        )
        .unwrap(),
    );
    assert_eq!(got.shape, vec![2]);
    assert_close(got.f32_slice().unwrap(), &[-1.0, 0.5], 1e-6, "matvec");

    // Error messages
    let bad_batch = r#"
fn bad(a: Tensor[f32, 2, 1, 4, 8], b: Tensor[f32, 3, 4, 8, 6]) -> Tensor[f32, 2, 3, 4, 6]:
    std.tensor.matmul(a, b)
"#;
    let (ast, _) = telvax_parser::parse(bad_batch);
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.iter().any(|d| d
            .message
            .contains("cannot broadcast batch dims [2, 1] and [3, 4]")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

#[test]
fn top_k_and_seeded_sample_are_deterministic() {
    let i = load(OPS);
    let (idx, vals) = match i
        .call(
            "topk",
            vec![
                t_f32(vec![6], vec![1.0, 3.0, 3.0, 2.0, 3.0, 0.0]),
                Value::Int(3),
            ],
        )
        .unwrap()
    {
        Value::Tuple(items) => (items[0].clone(), items[1].clone()),
        other => panic!("expected tuple, got {other:?}"),
    };
    assert_eq!(
        out_tensor(idx)
            .array
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .values(),
        &[1, 2, 4]
    );
    assert_close(
        out_tensor(vals).f32_slice().unwrap(),
        &[3.0, 3.0, 3.0],
        1e-6,
        "top_k",
    );

    let logits = t_f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    for (temp, top_p, tk) in [(1.0, 1.0, 0), (0.5, 0.9, 2), (2.0, 0.5, 3)] {
        let args = |seed| {
            vec![
                logits.clone(),
                Value::Int(seed),
                Value::Float(temp),
                Value::Float(top_p),
                Value::Int(tk),
            ]
        };
        let a = i.call("draw", args(42)).unwrap();
        let b = i.call("draw", args(42)).unwrap();
        assert_eq!(
            a.to_string(),
            b.to_string(),
            "sample must be deterministic for the same seed"
        );
        assert_eq!(
            i.call("draw", args(42)).unwrap().to_string(),
            i.call(
                "draw",
                vec![
                    logits.clone(),
                    Value::Int(42),
                    Value::Float(temp),
                    Value::Float(top_p),
                    Value::Int(tk)
                ]
            )
            .unwrap()
            .to_string()
        );
    }
    // Invalid arguments
    check_err(
        OPS,
        "draw",
        vec![
            logits.clone(),
            Value::Int(1),
            Value::Float(0.0),
            Value::Float(1.0),
            Value::Int(0),
        ],
        "temperature must be positive, found 0",
    );
    check_err(
        OPS,
        "topk",
        vec![logits.clone(), Value::Int(5)],
        "std.tensor.top_k: k is 5 but the last dimension is 4",
    );
    check_err(
        OPS,
        "draw",
        vec![
            logits,
            Value::Int(1),
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Int(5),
        ],
        "k is 5 but the last dimension is 4",
    );
}

/// RFC 0048 acceptance 7: CPU GEMM microbenchmark on [4,16,64] x [64,256].
#[test]
#[ignore]
fn gemm_microbenchmark() {
    let prog = r#"
fn mm(a: Tensor[f32, 4, 16, 64], b: Tensor[f32, 64, 256]) -> Tensor[f32, 4, 16, 256]:
    std.tensor.matmul(a, b)
"#;
    let i = load(prog);
    let a = t_f32(
        vec![4, 16, 64],
        (0..4096).map(|k| (k as f32) * 0.001).collect(),
    );
    let b = t_f32(
        vec![64, 256],
        (0..16384).map(|k| (k as f32) * 0.0005 - 2.0).collect(),
    );
    let mut total = std::time::Duration::ZERO;
    let runs = 10;
    for _ in 0..runs {
        let t0 = std::time::Instant::now();
        let _ = i.call("mm", vec![a.clone(), b.clone()]).unwrap();
        total += t0.elapsed();
    }
    println!(
        "RFC 0048 CPU GEMM [4,16,64] x [64,256] -> [4,16,256] (f32): {:.2} ms mean over {runs} runs",
        total.as_secs_f64() * 1000.0 / runs as f64
    );
}
