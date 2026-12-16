#![cfg(feature = "llvm")]

//! Differential tests for the native `std.image` kernels: the same PNG/JPEG pixels go through
//! the interpreter and through MLIR, with f32 tolerance on every result.

use std::path::PathBuf;

use telvax_mlir::{JitValue, emit_mlir, jit_call, lower};
use telvax_runtime::{Caps, Interp, Value};

fn hir(src: &str) -> telvax_hir::hir::Program {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (h, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    h
}

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/tests/data")
        .join(name)
        .to_str()
        .unwrap()
        .to_string()
}

/// Decode with the interpreter (the same Rust decoder both paths use) so the JIT test starts from
/// exactly the pixels of the real PNG/JPEG, not from a hand-written array.
fn pixels(name: &str) -> (usize, usize, Vec<f32>) {
    let h = hir(r#"
fn load(path: Text) -> Result[Tensor[f32, H, W, 3], Text]:
    return std.image.load(path)
"#);
    let i = Interp::with_caps(h, false, Caps::ALL).unwrap();
    let out = i
        .call("load", vec![Value::str(fixture(name))])
        .unwrap_or_else(|e| panic!("load {name}: {e}"));
    let Value::Ok(v) = out else {
        panic!("load {name} returned Err: {out:?}")
    };
    let Value::Tensor(t) = *v else {
        panic!("load {name} did not return a tensor")
    };
    (
        t.shape[0],
        t.shape[1],
        t.f32_slice().expect("f32 pixels").to_vec(),
    )
}

/// A program with the decoded pixels written as an `f32` literal, so both backends see the same
/// tensor. `{:?}` on `f32` round-trips exactly through the Telvax float parser.
fn program(h: usize, w: usize, px: &[f32]) -> String {
    let values = px
        .iter()
        .map(|x| format!("{:?}", x))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        r#"
fn img() -> Tensor[f32, {h}, {w}, 3]:
    std.tensor.from_vec([{values}])

fn resize_sum() -> f32:
    std.tensor.sum(std.image.resize(img(), 6, 5))

fn resize_at(y: i32, x: i32, c: i32) -> f32:
    std.image.resize(img(), 6, 5)[y][x][c]

fn normalize_sum() -> f32:
    std.tensor.sum(std.image.normalize(img(), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))

fn normalize_at(y: i32, x: i32, c: i32) -> f32:
    std.image.normalize(img(), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[y][x][c]

fn chained_sum() -> f32:
    let small = std.image.resize(img(), 6, 5)
    std.tensor.sum(std.image.normalize(small, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))
"#
    )
}

fn near(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
        "{what}: native {got} vs interpreted {want}"
    );
}

fn differential(name: &str) {
    let (h, w, px) = pixels(name);
    let src = program(h, w, &px);
    let hir = hir(&src);
    let interp = Interp::new(hir.clone()).unwrap();
    for f in ["resize_sum", "normalize_sum", "chained_sum"] {
        let Value::Float(want) = interp.call(f, vec![]).unwrap() else {
            panic!("{f}")
        };
        let JitValue::Float(got) = jit_call(&hir, f, &[]).unwrap_or_else(|e| panic!("{f}: {e}"))
        else {
            panic!("{f}")
        };
        near(got, want, &format!("{name}/{f}"));
    }
    for (f, indices) in [
        ("resize_at", vec![(0, 0, 0), (1, 3, 1), (4, 5, 2)]),
        (
            "normalize_at",
            vec![(0, 0, 0), (1, 3, 1), (h - 1, w - 1, 2)],
        ),
    ] {
        for (y, x, c) in indices {
            let args = vec![Value::Int(y as i64), Value::Int(x as i64), Value::Int(c)];
            let Value::Float(want) = interp.call(f, args).unwrap() else {
                panic!("{f}")
            };
            let jargs = [
                JitValue::Int(y as i64),
                JitValue::Int(x as i64),
                JitValue::Int(c),
            ];
            let JitValue::Float(got) =
                jit_call(&hir, f, &jargs).unwrap_or_else(|e| panic!("{f}: {e}"))
            else {
                panic!("{f}")
            };
            near(got, want, &format!("{name}/{f}[{y},{x},{c}]"));
        }
    }
}

#[test]
fn native_resize_and_normalize_match_the_interpreter_on_a_png() {
    differential("rgb.png");
}

#[test]
fn native_resize_and_normalize_match_the_interpreter_on_a_jpeg() {
    differential("rgb.jpg");
}

#[test]
fn native_guards_name_the_bad_dimension_and_the_bad_list() {
    let (h, w, px) = pixels("rgb.png");
    let src = program(h, w, &px);
    let mlir = emit_mlir(&hir(&src), false).unwrap();
    assert!(
        mlir.contains("std.image.resize: `width` and `height` must be positive"),
        "the resize guard is missing from the MLIR"
    );
    assert!(
        mlir.contains("std.image.resize: result is over the 100 MB image limit"),
        "the size limit guard is missing from the MLIR"
    );
    assert!(
        mlir.contains("std.image.normalize: argument 2 (mean) needs exactly 3 values"),
        "the mean guard is missing from the MLIR"
    );
    assert!(
        mlir.contains("std.image.normalize: argument 3 (std) must be positive and finite"),
        "the std guard is missing from the MLIR"
    );
}

#[test]
fn native_backend_diagnoses_image_ops_it_cannot_lower() {
    // `load`/`decode` keep their interpreter path: their `Result` and their symbolic shape are not
    // native types yet. The backend must say so rather than miscompile them.
    let load = hir(r#"
fn f(path: Text) -> Tensor[f32, H, W, 3]:
    return std.image.load(path).unwrap()
"#);
    let errs = lower(&telvax_mlir::context(), &load).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("native backend")),
        "expected an unsupported diagnostic, got {errs:?}"
    );

    // A runtime resize dimension leaves the shape symbolic; the native backend refuses it.
    let runtime_dim = hir(&format!(
        "fn f(w: Int) -> f32:\n    let t: Tensor[f32, 2, 3, 3] = std.tensor.from_vec([{}])\n    std.tensor.sum(std.image.resize(t, w, 2))\n",
        vec!["0.5"; 18].join(", ")
    ));
    let errs = lower(&telvax_mlir::context(), &runtime_dim).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("symbolic")),
        "expected a symbolic-shape diagnostic, got {errs:?}"
    );
}
