//! Native evaluation metrics and compiled lowering (RFC 0055 §2, #665).
//!
//! Reference values come from scikit-learn 1.10 (`roc_auc_score`, `f1_score`, `log_loss`) on the
//! same tiny and 19,827-row fixtures.

use telvax_runtime::{Interp, Value};

fn load(src: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).expect("globals should initialise")
}

fn run(src: &str, f: &str, args: Vec<Value>) -> Result<Value, String> {
    load(src).call(f, args).map_err(|e| e.to_string())
}

fn float_of(v: Value) -> f64 {
    match v {
        Value::Float(x) => x,
        other => panic!("expected Float, got {other:?}"),
    }
}

fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12,
        "expected {want}, got {got} (diff {})",
        got - want
    );
}

fn lcg_fixture(n: usize) -> (Vec<f64>, Vec<i64>) {
    let mut state: u64 = 665;
    let mut next = || {
        state = (1103515245u64.wrapping_mul(state).wrapping_add(12345)) & 0x7fff_ffff;
        state as f64 / 0x8000_0000u64 as f64
    };
    let mut scores = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let y = if next() < 0.08 { 1 } else { 0 };
        let mut s = 0.02 + 0.35 * y as f64 + (next() - 0.5) * 0.8;
        s = s.max(1e-9).min(1.0 - 1e-9);
        scores.push(s);
        labels.push(y);
    }
    (scores, labels)
}

const SRC: &str = r#"
type Pair:
    p: Float
    y: Int

fn auc_of(pairs: List[Pair]) -> Float:
    var sorted = pairs
    std.iter.sort_by_key(sorted, x => x.p)
    let n = int(std.iter.len(sorted))
    let pos = int(std.iter.sum(std.iter.map(sorted, x => x.y)))
    let neg = n - pos
    if pos == 0 or neg == 0:
        return 0.5
    var rank_sum = 0.0
    var i = 0
    while i < n:
        let p = sorted[i].p
        var j = i + 1
        while j < n and sorted[j].p == p:
            j = j + 1
        let avg_rank = float(i + 1 + j) / 2.0
        for k in range(i, j):
            if sorted[k].y == 1:
                rank_sum = rank_sum + avg_rank
        i = j
    return (rank_sum - float(pos * (pos + 1)) / 2.0) / float(pos * neg)

fn to_int(b: Bool) -> Int:
    if b:
        return 1
    return 0

fn metrics(scores: List[Float], labels: List[Int]) -> (Float, Float, Float, Float, Float):
    let prob = std.iter.map(std.iter.enumerate(scores), e => Pair(p: e.1, y: labels[e.0]))
    let auc = auc_of(prob)
    let std_auc = std.metrics.auc(scores, labels)
    let std_rs = std.metrics.rank_sum(scores, labels)
    let std_f1 = std.metrics.f1(scores, labels)
    let std_ll = std.metrics.log_loss(scores, labels)
    return (auc, std_auc, std_rs, std_f1, std_ll)
"#;

#[test]
fn tiny_fixture_matches_sklearn_including_ties_and_signed_zero() {
    let scores = vec![0.5, 0.5, 0.2, 0.9, 0.1, 0.0, -0.0];
    let labels = vec![1, 0, 0, 1, 0, 1, 0];
    let out = run(
        SRC,
        "metrics",
        vec![
            Value::f64_vec(scores.clone()),
            Value::i64_vec(labels.clone()),
        ],
    )
    .unwrap();
    let Value::Tuple(parts) = out else {
        panic!("expected tuple")
    };
    let auc = float_of(parts[0].clone());
    let std_auc = float_of(parts[1].clone());
    let rs = float_of(parts[2].clone());
    let f1 = float_of(parts[3].clone());
    let ll = float_of(parts[4].clone());
    near(auc, 0.6666666666666666);
    near(std_auc, auc);
    near(rs, auc * 3.0 * 4.0 + 3.0 * 4.0 / 2.0);
    near(f1, 0.6666666666666666);
    near(ll, 5.194133619808634);
}

#[test]
fn tiny_nan_scores_sort_last() {
    let src = r#"
fn f(s: List[Float], y: List[Int]) -> Float:
    return std.metrics.auc(s, y)
"#;
    let base = run(
        src,
        "f",
        vec![
            Value::f64_vec(vec![0.1, 0.4, 0.35, 0.8, 0.7, 0.2, -0.0, 0.0, 0.9]),
            Value::i64_vec(vec![0, 1, 1, 1, 0, 0, 0, 1, 0]),
        ],
    )
    .unwrap();
    near(float_of(base), 0.525);
    let with_nan = run(
        src,
        "f",
        vec![
            Value::f64_vec(vec![
                0.1,
                0.4,
                0.35,
                0.8,
                0.7,
                0.2,
                -0.0,
                0.0,
                0.9,
                f64::NAN,
            ]),
            Value::i64_vec(vec![0, 1, 1, 1, 0, 0, 0, 1, 0, 0]),
        ],
    )
    .unwrap();
    // The trailing NaN negative takes the last rank; the positive rank sum is unchanged,
    // so AUC scales from pos*neg = 4*5 to 4*6 (0.525 * 5/6 = 0.4375).
    near(float_of(with_nan), 0.4375);
}

#[test]
fn nineteen_thousand_rows_match_sklearn() {
    let (scores, labels) = lcg_fixture(19_827);
    let out = run(
        SRC,
        "metrics",
        vec![Value::f64_vec(scores), Value::i64_vec(labels)],
    )
    .unwrap();
    let Value::Tuple(parts) = out else {
        panic!("expected tuple")
    };
    near(float_of(parts[0].clone()), 0.8379057344825509);
    near(float_of(parts[1].clone()), 0.8379057344825509);
    near(float_of(parts[3].clone()), 0.5200579990333495);
    near(float_of(parts[4].clone()), 0.27837602413696083);
}

#[test]
fn named_errors_on_length_dtype_and_label_range() {
    let src = r#"
fn f(s: List[Float], y: List[Int]) -> Float:
    return std.metrics.auc(s, y)
"#;
    let err = run(
        src,
        "f",
        vec![Value::f64_vec(vec![0.1, 0.2]), Value::i64_vec(vec![0])],
    )
    .unwrap_err();
    assert!(err.contains("scores") && err.contains("labels"), "{err}");
    let err = run(
        src,
        "f",
        vec![
            Value::f64_vec(vec![0.1, 0.2, 0.3]),
            Value::i64_vec(vec![0, 2, 1]),
        ],
    )
    .unwrap_err();
    assert!(err.contains("labels") && err.contains("0 or 1"), "{err}");
    let err = run(
        src,
        "f",
        vec![
            Value::f64_vec(vec![0.1, 0.2]),
            Value::f64_vec(vec![0.0, 1.0]),
        ],
    )
    .unwrap_err();
    assert!(err.contains("labels") && err.contains("Int"), "{err}");
}
