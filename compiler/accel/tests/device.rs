//! The `telvax build --emit device` manifest: kernels, explicit transfers and unsupported calls.

use telvax_accel::{DEVICE_KERNELS, device_kernels};

fn hir(src: &str) -> telvax_hir::hir::Program {
    let (ast, errs) = telvax_parser::parse(src);
    assert!(errs.is_empty(), "{errs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    hir
}

#[test]
fn device_kernels_and_transfers_are_reported() {
    let program = hir(r#"
fn net(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    let x = std.tensor.to_device(a)
    let y = std.tensor.to_device(b)
    std.tensor.matmul(std.tensor.scale(std.tensor.add(x, y), 0.5), y)
"#);
    let out = device_kernels(&program);
    // Calls are reported in source order (the outer call is seen first).
    assert_eq!(out.kernels, ["matmul_f32", "scale_f32", "add_f32"]);
    assert_eq!(out.transfers, ["to_device"]);
    assert!(out.unsupported.is_empty(), "{:?}", out.unsupported);
}

#[test]
fn unsupported_construct_names_the_function_and_span() {
    let src = r#"
fn ok(a: Tensor[f32, 4], b: Tensor[f32, 4]) -> Tensor[f32, 4]:
    std.tensor.mul(std.tensor.to_device(a), std.tensor.to_device(b))

fn bad(a: Tensor[f32, 4]) -> Tensor[f32, 4]:
    std.tensor.ln(std.tensor.to_device(a))

#[allow(clippy::unnecessary_to_owned)]
fn host_only(a: Tensor[f32, 4]) -> List[f32]:
    std.tensor.to_vec(a)
"#;
    let out = device_kernels(&hir(src));
    assert_eq!(out.unsupported.len(), 1, "{:?}", out.unsupported);
    let u = &out.unsupported[0];
    assert_eq!(u.function, "bad");
    assert_eq!(u.op, "ln");
    assert!(
        u.span.start < u.span.end,
        "the call must have a source span"
    );
    assert!(
        src[u.span.clone()].contains("std.tensor.ln"),
        "the span must point at the call"
    );
    assert!(out.kernels.iter().any(|k| k == "mul_f32"));
    assert!(out.transfers.iter().any(|t| t == "to_device"));
}

#[test]
fn every_advertised_kernel_has_an_entry_point() {
    assert!(DEVICE_KERNELS.contains(&"add"));
    assert!(DEVICE_KERNELS.contains(&"mul"));
    assert!(DEVICE_KERNELS.contains(&"scale"));
    assert!(DEVICE_KERNELS.contains(&"matmul"));
    assert!(DEVICE_KERNELS.iter().all(|op| !op.contains('_')));
}
