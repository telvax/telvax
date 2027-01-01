//! Block-level fusion for two common two-statement idioms that produce a compact `f64` row
//! matrix with `std.iter.flat_map(std.iter.map(...), r => r)` and immediately consume it:
//!
//! * `let flat = ...; let sha = checksum(flat)` — streams the Arrow row-view columns straight
//!   into rounded little-endian f64 bytes and SHA-256, with no flattened `Vec<f64>` or rounded
//!   `Vec<f64>` allocation in between.
//! * `let flat = ...; let t: Tensor[f64, N, 9] = std.tensor.from_vec(flat)` — copies the compact
//!   row matrix once straight into an Arrow `Float64Array`, skipping the intermediate flattened
//!   `Vec<f64>` allocation and copy.
//!
//! Both plans only fire when the intermediate local is immutable and used exactly once, so
//! ordinary value semantics are preserved. Any mismatch returns `None` and the compiled block
//! executes the original statements unchanged.

use std::sync::atomic::Ordering;

use telvax_hir::hir::{self, ExprKind, LocalId};

use super::checksum_fusion;
use super::compile::{Code, expr};
use super::{Ctrl, Ctx, Interp, RuntimeError};
use crate::bytes;
use crate::std_impl;
use crate::value::{Args, Value, VecStorageRef};

pub(super) enum Plan {
    Checksum {
        rows: Code,
        dest: LocalId,
        scale: Option<f64>,
        want_hex: bool,
        paths: Vec<&'static str>,
    },
    Tensor {
        rows: Code,
        dest: LocalId,
        result: telvax_hir::Ty,
    },
}

fn call<'a>(e: &'a hir::Expr, path: &str) -> Option<&'a [hir::Expr]> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return None;
    };
    let ExprKind::Extern(p) = &callee.kind else {
        return None;
    };
    (p.joined() == path).then_some(args)
}

fn uses_local(e: &hir::Expr, id: LocalId) -> usize {
    fn walk(e: &hir::Expr, id: LocalId, n: &mut usize) {
        match &e.kind {
            ExprKind::Local(k) if *k == id => *n += 1,
            ExprKind::Block(b) => {
                for s in &b.stmts {
                    match s {
                        hir::Stmt::Let { init, .. } => walk(init, id, n),
                        hir::Stmt::Expr(e) => walk(e, id, n),
                    }
                }
                if let Some(t) = &b.tail {
                    walk(t, id, n);
                }
            }
            ExprKind::Call { callee, args } => {
                walk(callee, id, n);
                for a in args {
                    walk(a, id, n);
                }
            }
            ExprKind::Array(items) | ExprKind::Tuple(items) => {
                for a in items {
                    walk(a, id, n);
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                walk(lhs, id, n);
                walk(rhs, id, n);
            }
            ExprKind::Unary { expr, .. }
            | ExprKind::Field { base: expr, .. }
            | ExprKind::Index { base: expr, .. } => {
                walk(expr, id, n);
            }
            ExprKind::Closure { body, .. } => walk(body, id, n),
            ExprKind::If {
                cond,
                then,
                otherwise,
            } => {
                walk(cond, id, n);
                for st in &then.stmts {
                    match st {
                        hir::Stmt::Let { init, .. } => walk(init, id, n),
                        hir::Stmt::Expr(e) => walk(e, id, n),
                    }
                }
                if let Some(t) = &then.tail {
                    walk(t, id, n);
                }
                if let Some(o) = otherwise {
                    walk(o, id, n);
                }
            }
            _ => {}
        }
    }
    let mut n = 0;
    walk(e, id, &mut n);
    n
}

/// Recognises `let flat = std.iter.flat_map(rows, r => r)` where `flat` is immutable and used
/// exactly once in the rest of the block (including the tail).
fn flatten_single<'a>(
    it: &Interp,
    stmts: &'a [hir::Stmt],
    tail: Option<&hir::Expr>,
) -> Option<(LocalId, &'a hir::Expr)> {
    let [hir::Stmt::Let { local, init }, ..] = stmts else {
        return None;
    };
    if local.mutable {
        return None;
    }
    let [rows, closure] = call(init, "std::iter::flat_map")? else {
        return None;
    };
    let ExprKind::Closure { params, body } = &closure.kind else {
        return None;
    };
    if params.len() != 1 || !matches!(&body.kind, ExprKind::Local(id) if *id == params[0].id) {
        return None;
    }
    let mut uses = 0;
    for st in &stmts[1..] {
        match st {
            hir::Stmt::Let { init, .. } => uses += uses_local(init, local.id),
            hir::Stmt::Expr(e) => uses += uses_local(e, local.id),
        }
    }
    if let Some(t) = tail {
        uses += uses_local(t, local.id);
    }
    if uses != 1 {
        return None;
    }
    let _ = it;
    Some((local.id, rows))
}

/// Returns `(consumer_offset, Plan)` when a statement in the rest of the block consumes the
/// flattened local in a fusible way; the consumer statement is skipped after the fused step runs.
pub(super) fn plan(
    it: &Interp,
    stmts: &[hir::Stmt],
    tail: Option<&hir::Expr>,
) -> Option<(usize, Plan)> {
    let (flat_id, rows) = flatten_single(it, stmts, tail)?;
    let rows_code = expr(it, rows);

    for (offset, st) in stmts.iter().enumerate().skip(1) {
        let consumer = match st {
            hir::Stmt::Let { init, .. } => init,
            hir::Stmt::Expr(e) => e,
        };
        if uses_local(consumer, flat_id) != 1 {
            continue;
        }
        let dest = st.dest_local()?;
        // 1. `checksum(flat)` where `checksum` is a fused checksum-shaped function.
        if let ExprKind::Call { callee, args } = &consumer.kind
            && let ExprKind::Fn(name) = &callee.kind
            && let [arg] = args.as_slice()
            && matches!(&arg.kind, ExprKind::Local(id) if *id == flat_id)
            && let Some(f) = it.fns.get(name)
            && let Some(fp) = checksum_fusion::function_plan(&f.body, &f.params)
        {
            let mut paths = fp.paths;
            paths.extend(["std::iter::flat_map", "std::iter::map"]);
            if fp.scale.is_some() {
                paths.push("std::math::round_to");
            }
            return Some((
                offset,
                Plan::Checksum {
                    rows: rows_code,
                    dest,
                    scale: fp.scale,
                    want_hex: fp.want_hex,
                    paths,
                },
            ));
        }
        // 2. `std.tensor.from_vec(flat)`.
        if let [arg] = call(consumer, "std::tensor::from_vec")?
            && matches!(&arg.kind, ExprKind::Local(id) if *id == flat_id)
        {
            return Some((
                offset,
                Plan::Tensor {
                    rows: rows_code,
                    dest,
                    result: consumer.ty.clone(),
                },
            ));
        }
        return None;
    }
    None
}

trait DestLocal {
    fn dest_local(&self) -> Option<LocalId>;
}

impl DestLocal for hir::Stmt {
    fn dest_local(&self) -> Option<LocalId> {
        match self {
            hir::Stmt::Let { local, .. } => Some(local.id),
            _ => None,
        }
    }
}

fn with_compact_f64<R>(v: &Value, f: impl FnOnce(&[f64]) -> R) -> Option<R> {
    let Value::Vec(vec) = v else { return None };
    vec.with_storage(|s| match s {
        VecStorageRef::F64(xs) | VecStorageRef::F64Rows { data: xs, .. } => Some(f(xs)),
        _ => None,
    })
}

/// Runs a fused block plan. Returns `None` when runtime conditions (mocks, profiling, caps or
/// unsupported storage) require executing the original statements through the fallback.
pub(super) fn run(plan: &Plan, it: &Interp, ctx: &mut Ctx) -> Option<Result<(), Ctrl>> {
    if it.mocked.load(Ordering::Relaxed) || it.profiling.load(Ordering::Relaxed) {
        return None;
    }
    match plan {
        Plan::Checksum {
            rows,
            dest,
            scale,
            want_hex,
            paths,
        } => {
            for &p in paths {
                if let Err(e) = it.require(p) {
                    return Some(Err(Ctrl::Fail(e)));
                }
            }
            let v = match rows(it, ctx) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let digest = match with_compact_f64(&v, |xs| {
                use sha2::Digest;
                let mut hasher = sha2::Sha256::new();
                let mut buf = [0u8; 64 * 1024];
                for chunk in xs.chunks(buf.len() / 8) {
                    let n = chunk.len() * 8;
                    if let Some(s) = scale {
                        for (i, &x) in chunk.iter().enumerate() {
                            buf[i * 8..i * 8 + 8]
                                .copy_from_slice(&bytes::round_with_scale(x, *s).to_le_bytes());
                        }
                    } else {
                        for (i, &x) in chunk.iter().enumerate() {
                            buf[i * 8..i * 8 + 8].copy_from_slice(&x.to_le_bytes());
                        }
                    }
                    hasher.update(&buf[..n]);
                }
                hasher.finalize().to_vec()
            }) {
                Some(d) => d,
                None => match bytes::sha256_floats_scaled(&v, *scale) {
                    Ok(d) => d,
                    Err(e) => return Some(Err(Ctrl::Fail(RuntimeError::new(e)))),
                },
            };
            let value = if *want_hex {
                Value::str(bytes::hex_encode(&digest))
            } else {
                Value::Native(crate::value::Native::Bytes(std::sync::Arc::new(digest)))
            };
            ctx.env.insert(*dest, value);
            Some(Ok(()))
        }
        Plan::Tensor { rows, dest, result } => {
            for p in ["std::iter::flat_map", "std::tensor::from_vec"] {
                if let Err(e) = it.require(p) {
                    return Some(Err(Ctrl::Fail(e)));
                }
            }
            let v = match rows(it, ctx) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let data = match with_compact_f64(&v, |xs| xs.to_vec()) {
                Some(data) => data,
                None => return None,
            };
            let mut args = Args::new();
            args.push(Value::f64_vec(data));
            let out = match std_impl::call_function(it, "std::tensor::from_vec", args, result) {
                Ok(v) => v,
                Err(e) => return Some(Err(Ctrl::Fail(e))),
            };
            ctx.env.insert(*dest, out);
            Some(Ok(()))
        }
    }
}
