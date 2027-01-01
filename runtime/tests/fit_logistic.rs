//! `std.ml.fit_logistic` against the interpreted L-BFGS path of `learn.optimize`.
//!
//! The reference loop below is the one in `learn/optimize.tvx`, driven by the same native
//! `std.ml.logistic_objective` and `std.ml.lbfgs_direction` kernels. Because the new kernel moves
//! that loop into Rust in the same arithmetic order, the two theta vectors must be identical.

use telvax_runtime::Interp;

const PROGRAM: &str = r#"import std.sparse.Sparse

fn six(xs: List[Float]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn dot(a: List[Float], b: List[Float]) -> Float:
    var s = 0.0
    var i = 0
    for v in a:
        s = s + v * b.get(i).unwrap()
        i = i + 1
    s

fn axpy(a: List[Float], k: Float, b: List[Float]) -> List[Float]:
    var out: List[Float] = []
    var i = 0
    for v in a:
        out.push(v + k * b.get(i).unwrap())
        i = i + 1
    out

fn largest(g: List[Float]) -> Float:
    var m = 0.0
    for v in g:
        m = std.math.max(m, std.math.abs(v))
    m

# The interpreted path: objective and direction are native kernels, the loop is Telvax.
fn minimize(f: (List[Float]) -> (Float, List[Float]), start: List[Float], iterations: Int, tol: Float) -> List[Float]:
    var theta = start
    var (fx, g) = f(theta)
    let stop = tol * std.math.max(1.0, largest(g))
    var ss: List[List[Float]] = []
    var ys: List[List[Float]] = []
    for it in range(iterations):
        let gmax = largest(g)
        if gmax < stop:
            break
        var dir = std.ml.lbfgs_direction(g, ss, ys)
        var slope = dot(g, dir)
        if slope >= 0.0:
            dir = g |> std.iter.map(v => -v)
            slope = dot(g, dir)
            ss = []
            ys = []
        var step = 1.0
        var next = axpy(theta, step, dir)
        var (fn_, gn) = f(next)
        var tries = 0
        while fn_ > fx + 1.0e-4 * step * slope and tries < 40:
            step = step / 2.0
            next = axpy(theta, step, dir)
            let (a2, b2) = f(next)
            fn_ = a2
            gn = b2
            tries = tries + 1
        if fn_ > fx + 1.0e-4 * step * slope:
            break
        let s = axpy(next, -1.0, theta)
        let yv = axpy(gn, -1.0, g)
        if dot(s, yv) > 1.0e-12:
            ss.push(s)
            ys.push(yv)
            if ss.len() > 10:
                ss = ss.skip(1)
                ys = ys.skip(1)
        theta = next
        let moved = (fx - fn_) / std.math.max(std.math.max(std.math.abs(fx), std.math.abs(fn_)), 1.0)
        fx = fn_
        g = gn
        if moved <= 2.2e-9:
            break
    theta

fn interpreted_fit(x: Sparse, y: List[Int], k: Int, c: Float, iterations: Int) -> List[Float]:
    var start: List[Float] = []
    for i in range(x.cols() * k + k):
        start.push(0.0)
    minimize((t: List[Float]) => std.ml.logistic_objective(x, y, t, k, c), start, iterations, 1.0e-6)

fn dataset() -> (Sparse, List[Int]):
    let rows: List[List[(Int, Float)]] = [
        [(0, 1.0), (1, 0.4)], [(1, 1.0), (2, 0.2)], [(2, 1.0)],
        [(0, 0.7), (2, 0.6)], [(1, 0.8)], [(2, 0.9), (0, 0.1)],
        [(0, 1.0), (2, 0.3)], [(1, 0.5), (2, 0.5)],
    ]
    (std.sparse.from_rows(rows, 3), [0, 1, 2, 0, 1, 2, 0, 1])

fn parity() -> Text:
    let (x, y) = dataset()
    let native = std.ml.fit_logistic(x, y, 3, 1.0, 200)
    let interpreted = interpreted_fit(x, y, 3, 1.0, 200)
    f"{six(native)} | {six(interpreted)} | {native == interpreted}"

fn stable_seed() -> Text:
    let (x, y) = dataset()
    let a = std.ml.fit_logistic(x, y, 3, 1.0, 60)
    let b = std.ml.fit_logistic(x, y, 3, 1.0, 60)
    f"{a == b} {six(a) == six(b)}"

fn bad_label() -> List[Float]:
    let (x, _) = dataset()
    std.ml.fit_logistic(x, [0, 1, 3, 0, 1, 2, 0, 1], 3, 1.0, 10)

fn bad_rows() -> List[Float]:
    let (x, _) = dataset()
    std.ml.fit_logistic(x, [0, 1, 2], 3, 1.0, 10)

fn bad_c() -> List[Float]:
    let (x, y) = dataset()
    std.ml.fit_logistic(x, y, 3, 0.0, 10)

fn bad_iterations() -> List[Float]:
    let (x, y) = dataset()
    std.ml.fit_logistic(x, y, 3, 1.0, -1)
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
fn native_and_interpreted_fits_are_identical() {
    let out = load().call("parity", vec![]).unwrap().to_string();
    let parts: Vec<&str> = out.split(" | ").collect();
    assert_eq!(parts.len(), 3, "{out}");
    assert_eq!(parts[0], parts[1], "native and interpreted theta differ");
    assert_eq!(parts[2], "True", "{out}");
}

#[test]
fn the_same_inputs_always_give_the_same_fit() {
    let out = load().call("stable_seed", vec![]).unwrap().to_string();
    assert_eq!(out, "True True", "{out}");
}

#[test]
fn invalid_arguments_are_named_errors() {
    let i = load();
    for (name, needle) in [
        ("bad_label", "fit_logistic: the label of row 2 is 3"),
        ("bad_rows", "fit_logistic: 3 labels for 8 rows"),
        ("bad_c", "fit_logistic: c is 0"),
        ("bad_iterations", "fit_logistic: iterations is -1"),
    ] {
        let e = i.call(name, vec![]).unwrap_err().to_string();
        assert!(e.contains(needle), "{name}: {e}");
    }
}
