//! Native streaming logistic SGD kernel and deterministic accumulation contract (RFC 0050, #634/#635).

use telvax_runtime::Interp;

const X: &str = "std.tensor.from_vec([1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 0.0, -1.0, 3.0, 0.2])";
const Y: &str = "std.tensor.from_vec([0.0, 1.0, 0.0, 1.0, 1.0])";

const PROGRAM: &str = r#"fn alt(i: Int) -> Float:
    if i % 4 == 0:
        return 1.0e16
    if i % 4 == 1:
        return 1.0
    if i % 4 == 2:
        return -1.0
    -1.0e16

type SgdRow:
    a: Float
    b: Float
    y: Float

fn fit(x: Tensor[f64, N, D], y: Tensor[f64, N], epochs: Int, lr: Float, bs: Int, l2: Float) -> Text:
    let m = std.ml.fit_logistic_sgd(x, y, epochs, lr, bs, l2)
    let w = m.weights() |> std.iter.map(v => f"{v:.17e}") |> std.text.join(",")
    f"{w}|{m.bias():.17e}"

fn preds(x: Tensor[f64, N, D], y: Tensor[f64, N], epochs: Int, lr: Float, bs: Int, l2: Float) -> Text:
    let m = std.ml.fit_logistic_sgd(x, y, epochs, lr, bs, l2)
    std.tensor.to_vec(std.ml.predict_logistic_sgd(m, x)) |> std.iter.map(v => f"{v:.17e}") |> std.text.join(",")

fn fit_arrow(epochs: Int, lr: Float, bs: Int, l2: Float) -> Text:
    let t: Table[SgdRow] = std.table.from_rows([SgdRow(a: 1.0, b: -0.5, y: 0.0), SgdRow(a: 0.25, b: 2.0, y: 1.0), SgdRow(a: -1.5, b: 0.75, y: 0.0), SgdRow(a: 0.0, b: -1.0, y: 1.0), SgdRow(a: 3.0, b: 0.2, y: 1.0)])
    let m = std.ml.fit_logistic_sgd_batches(t, "y", epochs, lr, bs, l2)
    let w = m.weights() |> std.iter.map(v => f"{v:.17e}") |> std.text.join(",")
    f"{w}|{m.bias():.17e}"

fn matmul_cancel(n: Int) -> Text:
    let xs: List[Float] = std.iter.map(range(0, n), alt)
    let x: Tensor[f64, 1, N] = std.tensor.from_vec(xs)
    let ones: Tensor[f64, N] = std.tensor.from_vec(std.iter.map(range(0, n), i => 1.0))
    f"{std.tensor.to_vec(std.tensor.matmul(x, ones))[0]:.17e}"

fn sum_cancel(n: Int) -> Text:
    let xs: List[Float] = std.iter.map(range(0, n), alt)
    let t: Tensor[f64, N] = std.tensor.from_vec(xs)
    f"{std.tensor.sum(t):.17e}|{std.iter.sum(xs):.17e}"

fn reference_fit() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    fit(x, y, 1, 0.1, 2, 0.01)

fn reference_preds() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    preds(x, y, 1, 0.1, 2, 0.01)

fn zero_epochs() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    fit(x, y, 0, 0.1, 2, 0.01)

fn no_l2() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    fit(x, y, 1, 0.1, 99, 0.0)

fn repeated_a() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    fit(x, y, 3, 0.1, 2, 0.01)

fn repeated_b() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    fit(x, y, 3, 0.1, 2, 0.01)

fn repeated_preds_a() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    preds(x, y, 3, 0.1, 2, 0.01)

fn repeated_preds_b() -> Text:
    let x: Tensor[f64, 5, 2] = XXX
    let y: Tensor[f64, 5] = YYY
    preds(x, y, 3, 0.1, 2, 0.01)

fn bad_epochs() -> Float:
    let x: Tensor[f64, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])
    let y: Tensor[f64, 2] = std.tensor.from_vec([0.0, 1.0])
    std.ml.fit_logistic_sgd(x, y, -1, 0.1, 2, 0.0).bias()

fn bad_lr() -> Float:
    let x: Tensor[f64, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])
    let y: Tensor[f64, 2] = std.tensor.from_vec([0.0, 1.0])
    std.ml.fit_logistic_sgd(x, y, 1, 0.0, 2, 0.0).bias()

fn bad_bs() -> Float:
    let x: Tensor[f64, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])
    let y: Tensor[f64, 2] = std.tensor.from_vec([0.0, 1.0])
    std.ml.fit_logistic_sgd(x, y, 1, 0.1, 0, 0.0).bias()

fn bad_l2() -> Float:
    let x: Tensor[f64, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])
    let y: Tensor[f64, 2] = std.tensor.from_vec([0.0, 1.0])
    std.ml.fit_logistic_sgd(x, y, 1, 0.1, 2, -0.1).bias()

fn bad_label() -> Float:
    let x: Tensor[f64, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])
    let y: Tensor[f64, 2] = std.tensor.from_vec([0.0, 0.5])
    std.ml.fit_logistic_sgd(x, y, 1, 0.1, 2, 0.0).bias()

"#;

fn load() -> Interp {
    let program = PROGRAM.replace("XXX", X).replace("YYY", Y);
    let (ast, perrs) = telvax_parser::parse(&program);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).unwrap()
}

fn call(interp: &Interp, name: &str, args: Vec<telvax_runtime::Value>) -> String {
    interp.call(name, args).unwrap().to_string()
}

#[test]
fn unpadded_final_batch_matches_numpy_reference() {
    let i = load();
    let out = call(&i, "reference_fit", vec![]);
    let (weights, bias) = out.split_once("|").unwrap();
    let w: Vec<f64> = weights.split(",").map(|v| v.parse().unwrap()).collect();
    let b: f64 = bias.parse().unwrap();
    assert!((w[0] - 0.16537021234297405).abs() < 1.0e-12, "{out}");
    assert!((w[1] - 0.026867574609337398).abs() < 1.0e-12, "{out}");
    assert!((b - 0.0482492834899823).abs() < 1.0e-12, "{out}");

    let preds = call(&i, "reference_preds", vec![]);
    let p: Vec<f64> = preds.split(",").map(|v| v.parse().unwrap()).collect();
    let want = [
        0.5498799628253985,
        0.5357705323515769,
        0.4552065762741409,
        0.5053452235787281,
        0.6340737437846166,
    ];
    for (got, want) in p.iter().zip(want) {
        assert!((got - want).abs() < 1.0e-12, "{preds}");
    }
}

#[test]
fn zero_epochs_batch_larger_than_n_l2_zero_and_bit_identity() {
    let i = load();
    let zero = call(&i, "zero_epochs", vec![]);
    let (zw, zb) = zero.split_once("|").unwrap();
    assert!(
        zw.split(",").all(|v| v.parse::<f64>().unwrap() == 0.0),
        "{zero}"
    );
    assert_eq!(zb.parse::<f64>().unwrap(), 0.0, "{zero}");

    let no_l2 = call(&i, "no_l2", vec![]);
    let (weights, bias) = no_l2.split_once("|").unwrap();
    let w: Vec<f64> = weights.split(",").map(|v| v.parse().unwrap()).collect();
    let b: f64 = bias.parse().unwrap();
    // batch_size > N: one unpadded batch of 5 rows, no regularization.
    assert!((w[0] - 0.0375).abs() < 1.0e-12, "{no_l2}");
    assert!((w[1] - 0.0095).abs() < 1.0e-12, "{no_l2}");
    assert!((b - 0.01).abs() < 1.0e-12, "{no_l2}");

    assert_eq!(
        call(&i, "repeated_a", vec![]),
        call(&i, "repeated_b", vec![])
    );
    assert_eq!(
        call(&i, "repeated_preds_a", vec![]),
        call(&i, "repeated_preds_b", vec![])
    );
}

#[test]
fn arrow_batch_entry_point_matches_tensor_entry_point() {
    let i = load();
    let arrow = call(
        &i,
        "fit_arrow",
        vec![
            telvax_runtime::Value::Int(1),
            telvax_runtime::Value::Float(0.1),
            telvax_runtime::Value::Int(2),
            telvax_runtime::Value::Float(0.01),
        ],
    );
    let program = format!(
        "{PROGRAM}\nfn tensor_fit() -> Text:\n    let x: Tensor[f64, 5, 2] = {X}\n    let y: Tensor[f64, 5] = {Y}\n    fit(x, y, 1, 0.1, 2, 0.01)\n"
    )
    .replace("XXX", X)
    .replace("YYY", Y);
    let (ast, _) = telvax_parser::parse(&program);
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.is_empty());
    let j = Interp::new(hir).unwrap();
    assert_eq!(arrow, call(&j, "tensor_fit", vec![]));
}

#[test]
fn pairwise_reductions_are_deterministic_at_block_boundaries() {
    let i = load();
    for n in [4, 128, 129, 256, 257, 513] {
        let m = call(
            &i,
            "matmul_cancel",
            vec![telvax_runtime::Value::Int(n as i64)],
        );
        let s = call(&i, "sum_cancel", vec![telvax_runtime::Value::Int(n as i64)]);
        assert_eq!(
            m,
            call(
                &i,
                "matmul_cancel",
                vec![telvax_runtime::Value::Int(n as i64)]
            )
        );
        assert_eq!(
            s,
            call(&i, "sum_cancel", vec![telvax_runtime::Value::Int(n as i64)])
        );
        let (ts, is) = s.split_once("|").unwrap();
        assert_eq!(ts, is, "tensor.sum and std.iter.sum disagree for n={n}");
        assert_eq!(m, ts, "matmul and sum disagree for n={n}");
        assert!(m.parse::<f64>().unwrap().is_finite());
    }
}

#[test]
fn invalid_arguments_are_named_errors() {
    let i = load();
    for (name, needle) in [
        ("bad_epochs", "fit_logistic_sgd: epochs is -1"),
        ("bad_lr", "fit_logistic_sgd: learning_rate is 0"),
        ("bad_bs", "fit_logistic_sgd: batch_size is 0"),
        ("bad_l2", "fit_logistic_sgd: l2 is -0.1"),
        ("bad_label", "fit_logistic_sgd: y[1] is 0.5"),
    ] {
        let e = i.call(name, vec![]).unwrap_err().to_string();
        assert!(e.contains(needle), "{name}: {e}");
    }

    // Static type errors are rejected at compile time, naming the kernel and argument.
    for (src, needle) in [
        (
            "fn f() -> Float:\n    let x: Tensor[f64, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])\n    let y: Tensor[f64, 1] = std.tensor.from_vec([0.0])\n    std.ml.fit_logistic_sgd(x, y, 1, 0.1, 2, 0.0).bias()\n",
            "x and y have different row counts",
        ),
        (
            "fn f() -> Float:\n    let x: Tensor[f32, 2, 2] = std.tensor.from_vec([0.0, 1.0, 1.0, 0.0])\n    let y: Tensor[f64, 2] = std.tensor.from_vec([0.0, 1.0])\n    std.ml.fit_logistic_sgd(x, y, 1, 0.1, 2, 0.0).bias()\n",
            "needs a Tensor[f64, N, D]",
        ),
    ] {
        let (ast, _) = telvax_parser::parse(src);
        let (_, diags) = telvax_hir::lower(&ast.unwrap());
        assert!(
            diags.iter().any(|d| d.message.contains(needle)),
            "{needle}: {:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
    }
}
