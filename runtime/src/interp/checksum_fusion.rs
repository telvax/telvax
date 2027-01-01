//! Fused native checksum chains over compact `f64` buffers.
//!
//! The common idiom `std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(
//! std.iter.map(xs, x => std.math.round_to(x, 9)))))` would otherwise allocate a full rounded
//! `Vec<f64>`, a full little-endian `Vec<u8>`, and then hash that buffer. Recognising the chain
//! before argument evaluation lets the runtime stream rounded little-endian f64 bytes straight
//! into SHA-256 through a stack chunk buffer, with exact byte parity and no intermediate heap
//! allocations. Anything outside the recognised subset returns `None` and evaluates normally.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use telvax_hir::hir::{self, ExprKind, LocalId};

use super::compile::{Code, eval_args, expr};
use super::{Ctrl, Ctx, Interp, RuntimeError};
use crate::bytes;
use crate::f64_expr;
use crate::std_impl;
use crate::value::{Native, Value};
use crate::vec_kernel::Bind;
use telvax_hir::Ty;

struct Chain<'a> {
    want_hex: bool,
    input: &'a hir::Expr,
    prog: Option<Arc<f64_expr::F64Program>>,
    paths: &'static [&'static str],
}

fn extern_path(e: &hir::Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Extern(p) => Some(p.joined()),
            _ => None,
        },
        _ => None,
    }
}

const PLAIN_PATHS: &[&str] = &["std::crypto::sha256", "std::bytes::from_floats"];
const HEX_PATHS: &[&str] = &[
    "std::crypto::sha256",
    "std::bytes::from_floats",
    "std::encoding::hex",
];
const MAP_PATHS: &[&str] = &[
    "std::crypto::sha256",
    "std::bytes::from_floats",
    "std::iter::map",
];
const HEX_MAP_PATHS: &[&str] = &[
    "std::crypto::sha256",
    "std::bytes::from_floats",
    "std::encoding::hex",
    "std::iter::map",
];

fn recognize<'a>(path: &str, args: &'a [hir::Expr]) -> Option<Chain<'a>> {
    let (want_hex, sha_args) = match path {
        "std::crypto::sha256" => (false, args),
        "std::encoding::hex"
            if args.len() == 1 && extern_path(&args[0]) == Some("std::crypto::sha256") =>
        {
            let ExprKind::Call {
                args: inner_args, ..
            } = &args[0].kind
            else {
                return None;
            };
            (true, inner_args.as_slice())
        }
        _ => return None,
    };
    let [bytes_expr] = sha_args else { return None };
    if extern_path(bytes_expr) != Some("std::bytes::from_floats") {
        return None;
    }
    let ExprKind::Call {
        args: from_args, ..
    } = &bytes_expr.kind
    else {
        return None;
    };
    let [values_expr] = from_args.as_slice() else {
        return None;
    };

    let (input, prog, paths) = if extern_path(values_expr) == Some("std::iter::map") {
        let ExprKind::Call { args: map_args, .. } = &values_expr.kind else {
            return None;
        };
        let [input_expr, closure_expr] = map_args.as_slice() else {
            return None;
        };
        let ExprKind::Closure { params, body } = &closure_expr.kind else {
            return None;
        };
        if params.len() != 1 {
            return None;
        }
        let prog = f64_expr::compile_f64(body, &[], vec![(params[0].id, Bind::Param)])?;
        (
            input_expr,
            Some(prog),
            if want_hex { HEX_MAP_PATHS } else { MAP_PATHS },
        )
    } else {
        (
            values_expr,
            None,
            if want_hex { HEX_PATHS } else { PLAIN_PATHS },
        )
    };
    Some(Chain {
        want_hex,
        input,
        prog,
        paths,
    })
}

fn check_caps(interp: &Interp, paths: &[&'static str]) -> Option<Result<(), Ctrl>> {
    if interp.profiling.load(Ordering::Relaxed) || interp.mocked.load(Ordering::Relaxed) {
        return None;
    }
    for &p in paths {
        if let Err(e) = interp.require(p) {
            return Some(Err(Ctrl::Fail(e)));
        }
    }
    Some(Ok(()))
}

fn finish(want_hex: bool, digest: Vec<u8>) -> Value {
    if want_hex {
        Value::str(bytes::hex_encode(&digest))
    } else {
        Value::Native(Native::Bytes(Arc::new(digest)))
    }
}

/// Compile-time fusion for the fast closure-tree interpreter.
#[allow(dead_code)]
pub(super) fn compile(it: &Interp, path: &str, args: &[hir::Expr], result: &Ty) -> Option<Code> {
    let chain = recognize(path, args)?;
    if check_caps(it, chain.paths)?.is_err() {
        // Capability checks depend on runtime caps, so compile the ordinary path instead.
        return None;
    }
    let input = expr(it, chain.input);
    let fallback_codes = super::compile::args(it, args);
    let path_owned = path.to_string();
    let result_ty = result.clone();
    let prog = chain.prog;
    let want_hex = chain.want_hex;
    let paths = chain.paths;
    Some(Box::new(move |it, ctx| {
        if it.mocked.load(Ordering::Relaxed) || it.profiling.load(Ordering::Relaxed) {
            let values = eval_args(&fallback_codes, it, ctx)?;
            if it.mocked.load(Ordering::Relaxed)
                && let Some(mock) = it.mock_for(&path_owned)
            {
                return it.apply_at(&mock, values, ctx.depth);
            }
            return Ok(std_impl::call_function(
                it,
                &path_owned,
                values,
                &result_ty,
            )?);
        }
        for &p in paths {
            it.require(p).map_err(Ctrl::Fail)?;
        }
        let v = input(it, ctx)?;
        let digest = bytes::sha256_floats(&v, prog.as_deref()).map_err(RuntimeError::new)?;
        Ok(finish(want_hex, digest))
    }))
}

/// Tree-walker fusion for profiled / debugged / covered runs.
pub(super) fn try_call(
    interp: &Interp,
    path: &str,
    args: &[hir::Expr],
    ctx: &mut Ctx,
) -> Option<Result<Value, Ctrl>> {
    let chain = recognize(path, args)?;
    if let Err(e) = check_caps(interp, chain.paths)? {
        return Some(Err(e));
    }
    let v = match interp.eval(chain.input, ctx) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let digest = match bytes::sha256_floats(&v, chain.prog.as_deref()) {
        Ok(d) => d,
        Err(e) => return Some(Err(Ctrl::Fail(RuntimeError::new(e)))),
    };
    Some(Ok(finish(chain.want_hex, digest)))
}

/// Recognises a function whose whole body is the common checksum idiom
/// `let rounded = std.iter.map(xs, x => std.math.round_to(x, k));
///  return std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(rounded)))`
/// (or its `sha256` variant without `hex`), compiling it to a single pass over the input with
/// only one contiguous byte buffer between the rounding and the hash. The input is never
/// mutated, so shared vectors keep their ordinary value semantics.
pub(super) struct FunctionPlan {
    pub param: LocalId,
    pub scale: Option<f64>,
    pub want_hex: bool,
    pub paths: Vec<&'static str>,
}

/// Derives the rounding scale and hash/hex shape of a checksum-shaped function body.
pub(super) fn function_plan(fn_body: &hir::Block, params: &[hir::Local]) -> Option<FunctionPlan> {
    let [
        hir::Stmt::Let {
            local: rounded_id,
            init,
        },
    ] = fn_body.stmts.as_slice()
    else {
        return None;
    };
    let Some(ret) = &fn_body.tail else {
        return None;
    };
    let ret = match &ret.kind {
        ExprKind::Return(Some(e)) => e.as_ref(),
        _ => ret.as_ref(),
    };
    let ExprKind::Call {
        callee,
        args: ret_args,
    } = &ret.kind
    else {
        return None;
    };
    let ExprKind::Extern(ret_path) = &callee.kind else {
        return None;
    };
    let chain = recognize(ret_path.joined(), ret_args)?;
    let ExprKind::Local(id) = &chain.input.kind else {
        return None;
    };
    if *id != rounded_id.id {
        return None;
    }

    let ExprKind::Call {
        callee,
        args: map_args,
    } = &init.kind
    else {
        return None;
    };
    let ExprKind::Extern(p) = &callee.kind else {
        return None;
    };
    if p.joined() != "std::iter::map" {
        return None;
    }
    let [input_expr, closure_expr] = map_args.as_slice() else {
        return None;
    };
    let ExprKind::Local(param_id) = &input_expr.kind else {
        return None;
    };
    if params.first().map(|p| p.id) != Some(*param_id) {
        return None;
    }
    let ExprKind::Closure { params, body } = &closure_expr.kind else {
        return None;
    };
    if params.len() != 1 {
        return None;
    }
    let prog = f64_expr::compile_f64(body, &[], vec![(params[0].id, Bind::Param)])?;
    let mut paths = chain.paths.to_vec();
    paths.push("std::iter::map");
    Some(FunctionPlan {
        param: *param_id,
        scale: prog.round_scale(),
        want_hex: chain.want_hex,
        paths,
    })
}

/// Recognises a function whose whole body is the common checksum idiom and compiles it to a
/// single pass over the input with only one contiguous byte buffer between rounding and hashing.
/// The input is never mutated, so shared vectors keep their ordinary value semantics.
pub(super) fn function(it: &Interp, fn_body: &hir::Block, params: &[hir::Local]) -> Option<Code> {
    let plan = function_plan(fn_body, params)?;
    if check_caps(it, &plan.paths)?.is_err() {
        return None;
    }
    let param = plan.param;
    let want_hex = plan.want_hex;
    let paths = plan.paths;
    let fallback = super::compile::block(it, fn_body);
    Some(Box::new(move |it, ctx| {
        if it.mocked.load(Ordering::Relaxed) || it.profiling.load(Ordering::Relaxed) {
            return fallback(it, ctx);
        }
        for &p in &paths {
            it.require(p).map_err(Ctrl::Fail)?;
        }
        let v = ctx.env.get(&param).cloned().ok_or_else(unbound)?;
        let digest = bytes::sha256_floats_scaled(&v, plan.scale).map_err(RuntimeError::new)?;
        Ok(finish(want_hex, digest))
    }))
}

fn unbound() -> Ctrl {
    Ctrl::Fail(RuntimeError::new("unbound local"))
}
