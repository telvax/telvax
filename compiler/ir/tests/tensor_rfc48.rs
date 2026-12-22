//! RFC 0048 / 0050: interpreter/native bit-identity under the pairwise-128 contract.

#![cfg(feature = "llvm")]

use telvax_mlir::{JitValue, jit_call};

fn hir(src: &str) -> telvax_hir::hir::Program {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "{perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    hir
}

#[test]
fn interpreter_and_native_pairwise_128_are_bit_identical() {
    let mut xs = vec![1.0e16f32, 1.0, -1.0, -1.0e16];
    xs.extend(std::iter::repeat_n(0.1, 300));
    let list = xs
        .iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(", ");
    let a_list = format!("{list}, {list}");
    let ones = vec!["1.0"; xs.len()].join(", ");
    let src = format!(
        r#"
fn x() -> Tensor[f32, 304]:
    let v: List[Float] = [{list}]
    std.tensor.from_vec(v)

fn ones() -> Tensor[f32, 304]:
    let v: List[Float] = [{ones}]
    std.tensor.from_vec(v)

fn total() -> f32:
    std.tensor.sum(x())

fn mean() -> f32:
    std.tensor.mean(x())

fn dot() -> f32:
    std.tensor.dot(x(), ones())

fn gemm() -> f32:
    let a: Tensor[f32, 2, 304] = std.tensor.from_vec([{a_list}])
    let b: Tensor[f32, 304] = ones()
    std.tensor.sum(std.tensor.matmul(a, b))
"#
    );
    let h = hir(&src);
    let interp = telvax_runtime::Interp::new(h.clone()).unwrap();
    for f in ["total", "mean", "dot", "gemm"] {
        let telvax_runtime::Value::Float(want) = interp.call(f, vec![]).unwrap() else {
            panic!("{f}");
        };
        let JitValue::Float(got) = jit_call(&h, f, &[]).unwrap_or_else(|e| panic!("{f}: {e}"))
        else {
            panic!("{f}");
        };
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{f}: native {got} vs interpreted {want}"
        );
    }
}

#[test]
fn new_rfc48_ops_are_diagnosed_when_native_lowering_is_absent() {
    let h = hir(r#"
fn f() -> f32:
    let x: Tensor[f32, 4] = std.tensor.from_vec([1.0, 2.0, 3.0, 4.0])
    std.tensor.sum(std.tensor.silu(x))
"#);
    let e = jit_call(&h, "f", &[]).unwrap_err();
    assert!(e.contains("unsupported") || e.contains("not"), "{e}");
}
