//! `std.nn` on small, deterministic networks.
//!
//! The reference numbers are PyTorch's for the same operations, the same initial tensors and the
//! same seed (see `scripts/nn_reference.py`). They are checked with six decimals.

use telvax_runtime::{Interp, Value};

const PROGRAM: &str = r#"type Model:
    w: Tensor[f32, 2, 1]
    b: Tensor[f32, 1]

fn six(xs: List[f32]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn grads() -> Text:
    let x: Tensor[f32, 2, 2] = std.tensor.from_rows([[1.0, 2.0], [3.0, 4.0]])
    let y: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    let w: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.5], [-0.5]])
    let b: Tensor[f32, 1] = std.tensor.from_vec([0.25])
    let tape = std.nn.Tape.new()
    std.nn.bind(tape, "w", w)
    std.nn.bind(tape, "b", b)
    let p = std.nn.linear(tape, x, w, b)
    let loss = std.nn.mse(tape, p, y)
    let g = tape.backward(loss)
    let gw: Tensor[f32, 2, 1] = std.nn.grad(g, "w")
    let gb: Tensor[f32, 1] = std.nn.grad(g, "b")
    f"{six(std.tensor.to_vec(loss))} {six(std.tensor.to_vec(gw))} {six(std.tensor.to_vec(gb))}"

fn train_sgd() -> Text:
    let x: Tensor[f32, 4, 2] = std.tensor.from_rows([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    let y: Tensor[f32, 4, 1] = std.tensor.from_rows([[0.0], [0.0], [0.0], [1.0]])
    var w: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.1], [-0.2]])
    var b: Tensor[f32, 1] = std.tensor.from_vec([0.0])
    let opt = std.nn.SGD.new(0.5)
    var last: Tensor[f32, 1] = std.tensor.from_vec([0.0])
    for epoch in range(0, 100):
        let tape = std.nn.Tape.new()
        std.nn.bind(tape, "w", w)
        std.nn.bind(tape, "b", b)
        let p = std.nn.sigmoid(tape, std.nn.linear(tape, x, w, b))
        last = std.nn.bce(tape, p, y)
        tape.backward(last)
        std.nn.step(opt, tape)
        w = std.nn.param(tape, "w")
        b = std.nn.param(tape, "b")
    f"{six(std.tensor.to_vec(last))} {six(std.tensor.to_vec(w))} {six(std.tensor.to_vec(b))}"

fn train_adam() -> Text:
    let x: Tensor[f32, 4, 2] = std.tensor.from_rows([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    let y: Tensor[f32, 4, 1] = std.tensor.from_rows([[0.0], [0.0], [0.0], [1.0]])
    var w: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.1], [-0.2]])
    var b: Tensor[f32, 1] = std.tensor.from_vec([0.0])
    let opt = std.nn.Adam.new(0.1, 0.9, 0.999, 0.00000001)
    var last: Tensor[f32, 1] = std.tensor.from_vec([0.0])
    for epoch in range(0, 100):
        let tape = std.nn.Tape.new()
        std.nn.bind(tape, "w", w)
        std.nn.bind(tape, "b", b)
        let p = std.nn.sigmoid(tape, std.nn.linear(tape, x, w, b))
        last = std.nn.bce(tape, p, y)
        tape.backward(last)
        opt.step(tape)
        w = std.nn.param(tape, "w")
        b = std.nn.param(tape, "b")
    f"{six(std.tensor.to_vec(last))} {six(std.tensor.to_vec(w))} {six(std.tensor.to_vec(b))}"

fn softmax_grad() -> Text:
    let logits: Tensor[f32, 2, 3] = std.tensor.from_rows([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    let labels: Tensor[f32, 2] = std.tensor.from_vec([0.0, 2.0])
    let tape = std.nn.Tape.new()
    std.nn.bind(tape, "logits", logits)
    let loss = std.nn.cross_entropy(tape, logits, labels)
    let g = tape.backward(loss)
    let gw: Tensor[f32, 2, 3] = std.nn.grad(g, "logits")
    f"{six(std.tensor.to_vec(loss))} {six(std.tensor.to_vec(gw))}"

fn save_and_serve(path: Text) -> Text:
    var w: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    var b: Tensor[f32, 1] = std.tensor.from_vec([0.5])
    let x: Tensor[f32, 1, 2] = std.tensor.from_rows([[2.0, 3.0]])
    let tape = std.nn.Tape.new()
    std.nn.bind(tape, "w", w)
    std.nn.bind(tape, "b", b)
    let z = std.nn.linear(tape, x, w, b)
    std.model.save(Model(w: w, b: b), path).unwrap()
    let loaded: Result[Model, Text] = std.model.load(path)
    let m = loaded.unwrap()
    let served = std.nn.linear(tape, x, m.w, m.b)
    f"{six(std.tensor.to_vec(z))} {six(std.tensor.to_vec(served))}"

fn seeded(seed: Int) -> Text:
    let w: Tensor[f32, 2, 3] = std.nn.init(seed, 7)
    six(std.tensor.to_vec(w))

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

#[test]
fn gradients_match_pytorch() {
    let i = load();
    assert_eq!(
        i.call("grads", vec![]).unwrap().to_string(),
        "3.312500 -8.000000,-11.500000 -3.500000"
    );
    assert_eq!(
        i.call("softmax_grad", vec![]).unwrap().to_string(),
        "1.753109 -0.454985,0.122364,0.332620,0.166667,0.166667,-0.333333"
    );
}

#[test]
fn sgd_and_adam_train_the_same_network() {
    let i = load();
    let sgd = i.call("train_sgd", vec![]).unwrap().to_string();
    let adam = i.call("train_adam", vec![]).unwrap().to_string();
    assert_eq!(sgd, "0.229933 2.039129,2.015713 -3.308240");
    assert_eq!(adam, "0.093873 4.070091,4.049035 -6.099174");
}

#[test]
fn a_trained_model_is_saved_and_served() {
    let i = load();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/nn-model.safetensors"
    );
    let out = i.call("save_and_serve", vec![Value::str(path)]).unwrap();
    assert_eq!(out.to_string(), "8.500000 8.500000");
    std::fs::remove_file(path).ok();
}

#[test]
fn initialization_is_deterministic() {
    let i = load();
    let a = i.call("seeded", vec![Value::Int(42)]).unwrap().to_string();
    let b = i.call("seeded", vec![Value::Int(42)]).unwrap().to_string();
    let c = i.call("seeded", vec![Value::Int(43)]).unwrap().to_string();
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn shapes_are_checked_before_running() {
    let bad = r#"fn wrong(x: Tensor[f32, 2, 2], w: Tensor[f32, 3, 1], b: Tensor[f32, 1]) -> Tensor[f32, 2, 1]:
    let tape = std.nn.Tape.new()
    std.nn.linear(tape, x, w, b)
"#;
    let (ast, perrs) = telvax_parser::parse(bad);
    assert!(perrs.is_empty(), "{perrs:?}");
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("inner dimensions differ")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}
