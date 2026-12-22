//! Differential and determinism tests for the RFC 0050 (#635) pairwise f64 accumulation contract.

use telvax_runtime::Interp;

const PROGRAM: &str = r#"fn matmul_cancel(n: Int) -> Text:
    let xs: List[Float] = std.iter.map(range(0, n), i => if i % 4 == 0: 1.0e16 else: if i % 4 == 1: 1.0 else: if i % 4 == 2: -1.0 else: -1.0e16)
    let x = std.tensor.from_rows([xs])
    let ones = std.tensor.transpose(std.tensor.from_rows([std.iter.map(range(0, n), i => 1.0)]))
    f"{std.tensor.sum(std.tensor.matmul(x, ones)):.17e}"

fn sum_cancel(n: Int) -> Text:
    let xs: List[Float] = std.iter.map(range(0, n), i => if i % 4 == 0: 1.0e16 else: if i % 4 == 1: 1.0 else: if i % 4 == 2: -1.0 else: -1.0e16)
    let t = std.tensor.from_rows([xs])
    let o = std.tensor.from_rows([std.iter.map(range(0, n), i => 1.0)])
    f"{std.tensor.sum(t):.17e}|{std.iter.sum(xs):.17e}|{std.tensor.mean(t):.17e}|{std.tensor.sum(std.tensor.mul(t, o)):.17e}"
"#;

fn load() -> Interp {
    let (ast, perrs) = telvax_parser::parse(PROGRAM);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).unwrap()
}

fn call(i: &Interp, name: &str, n: i64) -> String {
    i.call(name, vec![telvax_runtime::Value::Int(n)])
        .unwrap()
        .to_string()
}

#[test]
fn pairwise_reductions_agree_and_are_bit_identical_across_block_boundaries() {
    let i = load();
    for n in [4, 127, 128, 129, 255, 256, 257, 383, 384, 513, 4096] {
        let m = call(&i, "matmul_cancel", n);
        let s = call(&i, "sum_cancel", n);
        assert_eq!(m, call(&i, "matmul_cancel", n));
        assert_eq!(s, call(&i, "sum_cancel", n));
        let parts = s.split("|").collect::<Vec<_>>();
        assert_eq!(parts.len(), 4, "{s}");
        let (ts, is, mean, dot) = (parts[0], parts[1], parts[2], parts[3]);
        assert_eq!(ts, is, "tensor.sum and std.iter.sum disagree for n={n}");
        assert_eq!(ts, dot, "pairwise product reduction disagrees for n={n}");
        assert_eq!(m, ts, "matmul and sum disagree for n={n}");
        let expected_mean = ts.parse::<f64>().unwrap() / n as f64;
        assert!(
            (mean.parse::<f64>().unwrap() - expected_mean).abs() < 1.0e-12,
            "mean disagrees for n={n}: {mean} vs {expected_mean}"
        );
        assert!(m.parse::<f64>().unwrap().is_finite());
    }
}
