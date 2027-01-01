//! Fuses `std.tensor.from_vec(std.iter.flat_map(xs, row => row))` into a single copy from a
//! compact `f64` row matrix into an Arrow `Float64Array`, skipping the intermediate flattened
//! `Vec<f64>` allocation and copy. Anything outside the identity-flatten pattern uses the
//! ordinary compiled path.

use std::sync::atomic::Ordering;

use telvax_hir::{
    Ty,
    hir::{self, ExprKind},
};

use super::compile::{Code, expr};
use super::{Ctrl, Interp, RuntimeError};
use crate::std_impl;
use crate::value::{Args, Value, VecStorageRef};

#[allow(dead_code)]
fn extern_path(e: &hir::Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Extern(p) => Some(p.joined()),
            _ => None,
        },
        _ => None,
    }
}

#[allow(dead_code)]
pub(super) fn compile(it: &Interp, args: &[hir::Expr], result: &Ty) -> Option<Code> {
    let [flat_expr] = args else { return None };
    if extern_path(flat_expr) != Some("std::iter::flat_map") {
        return None;
    }
    let ExprKind::Call {
        args: flat_args, ..
    } = &flat_expr.kind
    else {
        return None;
    };
    let [inner_expr, closure_expr] = flat_args.as_slice() else {
        return None;
    };
    let ExprKind::Closure { params, body } = &closure_expr.kind else {
        return None;
    };
    if params.len() != 1 || !matches!(&body.kind, ExprKind::Local(id) if *id == params[0].id) {
        return None;
    }
    for p in ["std::iter::flat_map", "std::tensor::from_vec"] {
        if let Err(e) = it.require(p) {
            let msg = e.to_string();
            return Some(Box::new(move |_, _| {
                Err(Ctrl::Fail(RuntimeError::new(msg.clone())))
            }));
        }
    }

    if std::env::var_os("TELVAX_DEBUG_FUSION").is_some() {
        eprintln!("TENSOR FUSION compiled");
    }
    let inner = expr(it, inner_expr);
    let closure_code = expr(it, closure_expr);
    let result_ty = result.clone();
    Some(Box::new(move |it, ctx| {
        let from_vec = |it: &Interp, v: Value| -> Result<Value, RuntimeError> {
            let mut a = Args::new();
            a.push(v);
            std_impl::call_function(it, "std::tensor::from_vec", a, &result_ty)
        };
        if it.mocked.load(Ordering::Relaxed) || it.profiling.load(Ordering::Relaxed) {
            let mut a = Args::new();
            a.push(inner(it, ctx)?);
            a.push(closure_code(it, ctx)?);
            let flat = std_impl::call_function(it, "std::iter::flat_map", a, &Ty::Unknown)?;
            return Ok(from_vec(it, flat)?);
        }
        for p in ["std::iter::flat_map", "std::tensor::from_vec"] {
            it.require(p).map_err(Ctrl::Fail)?;
        }
        let v = inner(it, ctx)?;
        let compact = match &v {
            Value::Vec(vec) => vec.with_storage(|s| {
                matches!(s, VecStorageRef::F64(_) | VecStorageRef::F64Rows { .. })
            }),
            _ => false,
        };
        if std::env::var_os("TELVAX_DEBUG_FUSION").is_some() {
            eprintln!("TENSOR FUSION run compact={compact}");
        }
        if !compact {
            let mut a = Args::new();
            a.push(v);
            a.push(closure_code(it, ctx)?);
            let flat = std_impl::call_function(it, "std::iter::flat_map", a, &Ty::Unknown)?;
            return Ok(from_vec(it, flat)?);
        }
        let Value::Vec(vec) = &v else { unreachable!() };
        let data = vec.with_storage(|s| match s {
            VecStorageRef::F64(xs) | VecStorageRef::F64Rows { data: xs, .. } => xs.to_vec(),
            _ => unreachable!(),
        });
        // A fresh unique `VecVal` lets `from_vec` take the buffer without another clone.
        Ok(from_vec(it, Value::f64_vec(data))?)
    }))
}
