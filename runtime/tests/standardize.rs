//! `std.tensor.standardize` and native column-statistics lowering (RFC 0055 §1, #664).

use telvax_runtime::{Interp, TensorVal, Value};

fn load(src: &str) -> Result<Interp, Vec<String>> {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    if !diags.is_empty() {
        return Err(diags.into_iter().map(|d| d.message).collect());
    }
    Ok(Interp::new(hir).expect("globals should initialise"))
}

fn run(src: &str, f: &str, args: Vec<Value>) -> Result<Value, String> {
    load(src)
        .expect("program should check")
        .call(f, args)
        .map_err(|e| e.to_string())
}

fn floats(v: Value) -> Vec<f64> {
    match v {
        Value::Vec(items) => items
            .snapshot()
            .into_iter()
            .map(|x| match x {
                Value::Float(f) => f,
                other => panic!("expected Float, got {other:?}"),
            })
            .collect(),
        other => panic!("expected a list, got {other:?}"),
    }
}

fn tensor_f64(v: Value) -> Vec<f64> {
    match v {
        Value::Tensor(t) => t.to_f64_vec(),
        other => panic!("expected a Tensor, got {other:?}"),
    }
}

fn pairwise_sum(xs: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    if xs.len() <= BLOCK {
        return xs.iter().copied().sum();
    }
    let mut totals: Vec<f64> = xs.chunks(BLOCK).map(|c| c.iter().copied().sum()).collect();
    while totals.len() > 1 {
        let mut next = Vec::with_capacity(totals.len().div_ceil(2));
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
fn standardize_tensor_computes_exact_pairwise_stats_and_reuses_them() {
    let src = r#"
fn fit(x: Tensor[f64, 300, 2], t: Tensor[f64, 5, 2]) -> (Tensor[f64, 300, 2], Tensor[f64, 2], Tensor[f64, 2], Tensor[f64, 5, 2]):
    let (sx, mu, sd) = std.tensor.standardize(x)
    let (st, _, _) = std.tensor.standardize(t, mu, sd)
    return (sx, mu, sd, st)
"#;
    let (n, d) = (300, 2);
    let x: Vec<f64> = (0..n)
        .flat_map(|i| [i as f64 * 0.1, (i % 5) as f64 * 0.0 + 4.0])
        .collect();
    let t = vec![1.0, 4.0, 7.0, 4.0, -3.0, 4.0, 0.0, 4.0, 100.0, 4.0];
    let out = run(
        src,
        "fit",
        vec![
            Value::Tensor(std::sync::Arc::new(TensorVal::from_f64(
                vec![n, d],
                x.clone(),
            ))),
            Value::Tensor(std::sync::Arc::new(TensorVal::from_f64(
                vec![5, d],
                t.clone(),
            ))),
        ],
    )
    .unwrap();
    let Value::Tuple(parts) = out else {
        panic!("expected tuple")
    };
    assert_eq!(parts.len(), 4);
    let (sx, mu, sd, st) = (
        tensor_f64(parts[0].clone()),
        tensor_f64(parts[1].clone()),
        tensor_f64(parts[2].clone()),
        tensor_f64(parts[3].clone()),
    );
    let mut expected_mu = Vec::new();
    let mut expected_sd = Vec::new();
    for j in 0..d {
        let col: Vec<f64> = (0..n).map(|i| x[i * d + j]).collect();
        let m = pairwise_sum(&col) / n as f64;
        let v = pairwise_sum(&col.iter().map(|z| (z - m) * (z - m)).collect::<Vec<_>>()) / n as f64;
        let s = if v.sqrt() == 0.0 { 1.0 } else { v.sqrt() };
        expected_mu.push(m);
        expected_sd.push(s);
    }
    assert_eq!(mu, expected_mu);
    assert_eq!(sd, expected_sd);
    for i in 0..n {
        for j in 0..d {
            assert_eq!(sx[i * d + j], (x[i * d + j] - mu[j]) / sd[j]);
        }
    }
    for i in 0..5 {
        for j in 0..d {
            assert_eq!(st[i * d + j], (t[i * d + j] - mu[j]) / sd[j]);
        }
    }
}

#[test]
fn standardize_reports_named_errors_for_shape_and_non_finite_stats() {
    let src = r#"
fn f(x: Tensor[f64, 3, 2]) -> (Tensor[f64, 3, 2], Tensor[f64, 2], Tensor[f64, 2]):
    return std.tensor.standardize(x)
"#;
    let bad = vec![1.0, f64::NAN, 2.0, 2.0, 3.0, 3.0];
    let err = run(
        src,
        "f",
        vec![Value::Tensor(std::sync::Arc::new(TensorVal::from_f64(
            vec![3, 2],
            bad,
        )))],
    )
    .unwrap_err();
    assert!(
        err.contains("std.tensor.standardize") && err.contains("non-finite"),
        "{err}"
    );

    let bad_shape = r#"
fn g(x: Tensor[f64, 2, 2], mu: Tensor[f64, 3], sd: Tensor[f64, 3]) -> (Tensor[f64, 2, 2], Tensor[f64, 3], Tensor[f64, 3]):
    return std.tensor.standardize(x, mu, sd)
"#;
    let diags = load(bad_shape)
        .err()
        .expect("shape mismatch should be a compile error");
    assert!(
        diags
            .iter()
            .any(|d| d.contains("std.tensor.standardize") && d.contains("3 column(s), expected 2")),
        "{diags:?}"
    );
}

#[test]
fn native_column_stats_loop_matches_interpreted_standardization() {
    let src = r#"
fn safe_std(s: Float) -> Float:
    if s == 0.0:
        return 1.0
    return s

fn scale(n: Int, d: Int) -> List[Float]:
    let rows = std.iter.map(range(0, n), i => std.iter.map(range(0, d), j => float((i * 3 + j * 7) % 11) - 5.0))
    let xtr = std.iter.map(rows, r => std.iter.map(std.iter.enumerate(r), e => e.1 * 2.0))
    var mu: List[Float] = []
    var sd: List[Float] = []
    for j in range(0, d):
        let col = std.iter.map(xtr, row => row[j])
        let m = std.iter.sum(col) / float(n)
        let v = std.iter.sum(std.iter.map(col, z => (z - m) * (z - m))) / float(n)
        mu = mu + [m]
        sd = sd + [safe_std(std.math.sqrt(v))]
    let sxtr = std.iter.map(xtr, row => std.iter.map(std.iter.enumerate(row), e => (e.1 - mu[e.0]) / sd[e.0]))
    return std.iter.flat_map(sxtr, row => row)
"#;
    let got = floats(run(src, "scale", vec![Value::Int(300), Value::Int(4)]).unwrap());
    let (n, d) = (300, 4);
    let x: Vec<f64> = (0..n)
        .flat_map(|i| (0..d).map(move |j| (((i * 3 + j * 7) % 11) as f64 - 5.0) * 2.0))
        .collect();
    let mut mu = Vec::new();
    let mut sd = Vec::new();
    for j in 0..d {
        let col: Vec<f64> = (0..n).map(|i| x[i * d + j]).collect();
        let m = pairwise_sum(&col) / n as f64;
        let v = pairwise_sum(&col.iter().map(|z| (z - m) * (z - m)).collect::<Vec<_>>()) / n as f64;
        let s = if v.sqrt() == 0.0 { 1.0 } else { v.sqrt() };
        mu.push(m);
        sd.push(s);
    }
    assert_eq!(got.len(), n * d);
    for i in 0..n {
        for j in 0..d {
            assert_eq!(got[i * d + j], (x[i * d + j] - mu[j]) / sd[j]);
        }
    }
}
