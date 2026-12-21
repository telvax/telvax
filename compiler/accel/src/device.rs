//! The device-kernel view of a program.
//!
//! `telvax build --emit device` uses this to say which native kernels a program needs and, when a
//! function cannot run that way, exactly which `std.tensor` construct made it unsupported. It is a
//! static description: no LLVM or GPU is needed to produce it. [`crate::ptx`] turns the same kernel
//! names into PTX for the CUDA driver API, and `telvax_runtime`'s `gpu` feature executes the
//! equivalent WGSL kernels over device buffers.

use telvax_hir::hir::{self, ExprKind, Stmt};

/// `std.tensor` operations with a device kernel. The first four are the kernels introduced for
/// device-resident `Tensor[f32, ..]` values (#592); the rest already had PTX kernels.
pub const DEVICE_KERNELS: &[&str] = &[
    "add", "mul", "scale", "matmul", "sub", "div", "relu", "sigmoid", "softmax", "sum", "mean",
    "dot",
];

/// Operations that prepare data on the host before it reaches the device. They are not kernels.
const HOST_ONLY: &[&str] = &[
    "zeros",
    "from_vec",
    "from_rows",
    "to_vec",
    "reshape",
    "transpose",
    "stack",
    "argmax",
    "to_device",
    "to_host",
];

fn kernel_entry(op: &str) -> String {
    format!("{op}_f32")
}

/// A `std.tensor` call with no device kernel, with the source span of the call that needs one.
#[derive(Debug, Clone, PartialEq)]
pub struct UnsupportedDevice {
    pub function: String,
    pub op: String,
    pub span: std::ops::Range<usize>,
}

/// The kernel requirements of a whole program.
#[derive(Debug, Default)]
pub struct DeviceKernels {
    /// Kernel entry points, in the order the calls appear in the source.
    pub kernels: Vec<String>,
    /// Explicit device transfers, in first-use order (`to_device` / `to_host`).
    pub transfers: Vec<String>,
    /// Calls that keep a function off the device path.
    pub unsupported: Vec<UnsupportedDevice>,
}

/// Describes which device kernels `program` needs and which constructs it cannot lower.
pub fn device_kernels(program: &hir::Program) -> DeviceKernels {
    let mut out = DeviceKernels::default();
    for f in &program.fns {
        walk_block(&f.body, &f.name, &mut |e, function| {
            let ExprKind::Call { callee, .. } = &e.kind else {
                return;
            };
            let ExprKind::Extern(path) = &callee.kind else {
                return;
            };
            if path.len() != 3 || path[0] != "std" || path[1] != "tensor" {
                return;
            }
            let op = path[2].as_str();
            if DEVICE_KERNELS.contains(&op) {
                let entry = kernel_entry(op);
                if !out.kernels.contains(&entry) {
                    out.kernels.push(entry);
                }
            } else if matches!(op, "to_device" | "to_host") {
                if !out.transfers.iter().any(|t| t == op) {
                    out.transfers.push(op.to_string());
                }
            } else if !HOST_ONLY.contains(&op) {
                out.unsupported.push(UnsupportedDevice {
                    function: function.to_string(),
                    op: op.to_string(),
                    span: e.span.clone(),
                });
            }
        });
    }
    out
}

fn walk_block(b: &hir::Block, function: &str, f: &mut impl FnMut(&hir::Expr, &str)) {
    for s in &b.stmts {
        match s {
            Stmt::Let { init, .. } => walk(init, function, f),
            Stmt::Expr(e) => walk(e, function, f),
        }
    }
    if let Some(t) = &b.tail {
        walk(t, function, f);
    }
}

fn walk(e: &hir::Expr, function: &str, f: &mut impl FnMut(&hir::Expr, &str)) {
    f(e, function);
    match &e.kind {
        ExprKind::Call { callee, args } => {
            walk(callee, function, f);
            for a in args {
                walk(a, function, f);
            }
        }
        ExprKind::Unary { expr, .. } => walk(expr, function, f),
        ExprKind::Binary { lhs, rhs, .. } => {
            walk(lhs, function, f);
            walk(rhs, function, f);
        }
        ExprKind::Block(b) => walk_block(b, function, f),
        ExprKind::If {
            cond,
            then,
            otherwise,
        } => {
            walk(cond, function, f);
            walk_block(then, function, f);
            if let Some(o) = otherwise {
                walk(o, function, f);
            }
        }
        ExprKind::Return(Some(x)) => walk(x, function, f),
        ExprKind::Field { base, .. } => walk(base, function, f),
        _ => {}
    }
}
