//! Compiled native lowering for evaluation metrics (RFC 0055 §2, #665).
//!
//! Recognises the canonical rank-sum AUC function and the F1 / log-loss accumulation loops from
//! their HIR once at compile time, then runs over compact `f64` score/probability and `i64` label
//! buffers. Every pattern check and runtime storage precondition must hold exactly; otherwise the
//! ordinary compiled code runs unchanged.

use std::sync::atomic::Ordering::Relaxed;

use telvax_hir::hir::{self, BinOp, ExprKind, Lit, LocalId};

use super::{Ctrl, Ctx, Interp};
use crate::value::{Value, VecStorageRef};

fn extern_path(e: &hir::Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Extern(p) => Some(p.joined()),
        _ => None,
    }
}

fn call<'a>(e: &'a hir::Expr, path: &str) -> Option<&'a [hir::Expr]> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return None;
    };
    if extern_path(callee) == Some(path) {
        Some(args)
    } else {
        None
    }
}

fn local(e: &hir::Expr) -> Option<LocalId> {
    match &e.kind {
        ExprKind::Local(id) => Some(*id),
        _ => None,
    }
}

fn float_lit(e: &hir::Expr) -> Option<f64> {
    match &e.kind {
        ExprKind::Lit(Lit::Float(x)) => Some(*x),
        _ => None,
    }
}

fn int_lit(e: &hir::Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Lit(Lit::Int(n)) => i64::try_from(*n).ok(),
        _ => None,
    }
}

fn hooks_off(it: &Interp) -> bool {
    !(it.covering.load(Relaxed)
        || it.profiling.load(Relaxed)
        || it.debugging.load(Relaxed)
        || it.mocked.load(Relaxed)
        || it.fuel.load(Relaxed) != u64::MAX)
}

/// Reads a compact `f64` score/probability column from a local value.
fn compact_scores(v: &Value) -> Option<Vec<f64>> {
    let Value::Vec(vec) = v else { return None };
    vec.with_storage(|s| match s {
        VecStorageRef::F64(xs) => Some(xs.to_vec()),
        VecStorageRef::I64(xs) => Some(xs.iter().map(|&i| i as f64).collect()),
        VecStorageRef::Boxed(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                match x {
                    Value::Float(f) => out.push(*f),
                    Value::Int(i) => out.push(*i as f64),
                    _ => return None,
                }
            }
            Some(out)
        }
        _ => None,
    })
}

/// Reads a compact `i64` label column from a local value.
fn compact_labels(v: &Value) -> Option<Vec<i64>> {
    let Value::Vec(vec) = v else { return None };
    vec.with_storage(|s| match s {
        VecStorageRef::I64(xs) => Some(xs.to_vec()),
        VecStorageRef::Boxed(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                match x {
                    Value::Int(i) => out.push(*i),
                    Value::Float(f) if f.is_finite() => out.push(*f as i64),
                    _ => return None,
                }
            }
            Some(out)
        }
        _ => None,
    })
}

/// Structural check that `f` is the canonical rank-sum AUC function: it sorts by `x.p`, sums
/// `x.y` for the positive count and returns the normalised rank sum.
fn is_rank_sum_auc(f: &hir::FnDef) -> bool {
    let [s0, s1, _s2, s3, s4, s5, s6, s7, s8, ..] = f.body.stmts.as_slice() else {
        return false;
    };
    let hir::Stmt::Let { local: sorted, .. } = s0 else {
        return false;
    };
    let hir::Stmt::Expr(s1_expr) = s1 else {
        return false;
    };
    let Some([sort_arg, sort_fn]) = call(s1_expr, "std::iter::sort_by_key") else {
        return false;
    };
    if local(sort_arg) != Some(sorted.id) || closure_field(sort_fn, "p").is_none() {
        return false;
    }
    let hir::Stmt::Let { local: pos, init } = s3 else {
        return false;
    };
    let Some([to_int_arg]) = call(init, "std::math::to_int") else {
        return false;
    };
    let Some([sum_arg]) = call(to_int_arg, "std::iter::sum") else {
        return false;
    };
    let Some([map_arg, map_fn]) = call(sum_arg, "std::iter::map") else {
        return false;
    };
    if local(map_arg) != Some(sorted.id) || closure_field(map_fn, "y").is_none() {
        return false;
    }
    let hir::Stmt::Let { init: neg_init, .. } = s4 else {
        return false;
    };
    let ExprKind::Binary {
        op: BinOp::Sub,
        rhs,
        ..
    } = &neg_init.kind
    else {
        return false;
    };
    if local(rhs) != Some(pos.id) {
        return false;
    }
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::If { then, .. },
        ..
    }) = s5
    else {
        return false;
    };
    let returns_half = matches!(then.tail.as_deref().and_then(float_lit), Some(0.5))
        || then.stmts.iter().any(|s| {
            matches!(
                s,
                hir::Stmt::Expr(hir::Expr {
                    kind: ExprKind::Return(Some(v)),
                    ..
                }) if float_lit(v) == Some(0.5)
            )
        });
    if !returns_half {
        return false;
    }
    let hir::Stmt::Let {
        local: rank_sum, ..
    } = s6
    else {
        return false;
    };
    let hir::Stmt::Let { .. } = s7 else {
        return false;
    };
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::While { .. },
        ..
    }) = s8
    else {
        return false;
    };
    let Some(tail) = f.body.tail.as_deref() else {
        return false;
    };
    let ExprKind::Binary {
        op: BinOp::Div,
        lhs,
        rhs,
    } = &tail.kind
    else {
        return false;
    };
    let Some([denom]) = call(rhs, "std::math::to_float") else {
        return false;
    };
    let ExprKind::Binary {
        op: BinOp::Mul,
        lhs: d_pos,
        ..
    } = &denom.kind
    else {
        return false;
    };
    local(d_pos) == Some(pos.id) && contains_local(lhs, rank_sum.id)
}

/// `x => x.field` closure.
fn closure_field(e: &hir::Expr, expected: &str) -> Option<()> {
    let ExprKind::Closure { params, body, .. } = &e.kind else {
        return None;
    };
    let [p] = params.as_slice() else {
        return None;
    };
    let ExprKind::Field { base, name } = &body.kind else {
        return None;
    };
    if local(base) == Some(p.id) && name == expected {
        Some(())
    } else {
        None
    }
}

fn contains_local(e: &hir::Expr, id: LocalId) -> bool {
    if local(e) == Some(id) {
        return true;
    }
    match &e.kind {
        ExprKind::Binary { lhs, rhs, .. } => contains_local(lhs, id) || contains_local(rhs, id),
        ExprKind::Call { args, .. } | ExprKind::Array(args) | ExprKind::Tuple(args) => {
            args.iter().any(|a| contains_local(a, id))
        }
        ExprKind::Unary { expr, .. } | ExprKind::Field { base: expr, .. } => {
            contains_local(expr, id)
        }
        ExprKind::Index { base, index } => contains_local(base, id) || contains_local(index, id),
        _ => false,
    }
}

/// Recognises `std.iter.map(std.iter.enumerate(scores), e => Pair(p: e.1, y: labels[e.0]))`,
/// returning `(scores_local, labels_local)`.
fn pairs_from_scores_labels(e: &hir::Expr) -> Option<(LocalId, LocalId)> {
    let [iter, closure] = call(e, "std::iter::map")? else {
        return None;
    };
    let [scores] = call(iter, "std::iter::enumerate")? else {
        return None;
    };
    let scores = local(scores)?;
    let ExprKind::Closure { params, body, .. } = &closure.kind else {
        return None;
    };
    let [e_param] = params.as_slice() else {
        return None;
    };
    let ExprKind::StructLit { name, fields } = &body.kind else {
        return None;
    };
    if name != "Pair" || fields.len() != 2 {
        return None;
    }
    let mut p = None;
    let mut y = None;
    for (fname, fexpr) in fields {
        match fname.as_str() {
            "p" => {
                let ExprKind::Field { base, name } = &fexpr.kind else {
                    return None;
                };
                if local(base) == Some(e_param.id) && name == "1" {
                    p = Some(());
                }
            }
            "y" => {
                let ExprKind::Index { base, index } = &fexpr.kind else {
                    return None;
                };
                let ExprKind::Field { base: eb, name } = &index.kind else {
                    return None;
                };
                if local(eb) == Some(e_param.id) && name == "0" {
                    y = Some(local(base)?);
                }
            }
            _ => return None,
        }
    }
    p?;
    Some((scores, y?))
}

/// Block-level lowering of `let pairs = map(enumerate(scores), ...); let auc = auc_of(pairs)`
/// into a single native AUC computation on compact buffers, skipping `Pair` allocation.
pub(super) struct AucBlockPlan {
    scores: LocalId,
    labels: LocalId,
    auc: LocalId,
}

pub(super) fn auc_block_plan(it: &Interp, stmts: &[hir::Stmt]) -> Option<(usize, AucBlockPlan)> {
    let [s0, s1, ..] = stmts else {
        return None;
    };
    let (pairs, pairs_init) = stmt_let(s0)?;
    let (scores, labels) = pairs_from_scores_labels(pairs_init)?;
    let (auc, auc_init) = stmt_let(s1)?;
    let ExprKind::Call { callee, args } = &auc_init.kind else {
        return None;
    };
    let [arg] = args.as_slice() else {
        return None;
    };
    let ExprKind::Fn(name) = &callee.kind else {
        return None;
    };
    if local(arg) != Some(pairs) {
        return None;
    }
    let f = it.fns.get(name)?;
    if !is_rank_sum_auc(f) {
        return None;
    }
    Some((
        2,
        AucBlockPlan {
            scores,
            labels,
            auc,
        },
    ))
}

pub(super) fn run_auc_block(
    plan: &AucBlockPlan,
    it: &Interp,
    ctx: &mut Ctx,
) -> Option<Result<(), Ctrl>> {
    if !hooks_off(it) {
        return None;
    }
    let scores = compact_scores(ctx.env.get(&plan.scores)?)?;
    let labels = compact_labels(ctx.env.get(&plan.labels)?)?;
    if scores.len() != labels.len() {
        return None;
    }
    let auc = match crate::metrics::auc(&scores, &labels) {
        Ok(v) => v,
        Err(e) => return Some(Err(Ctrl::Fail(e))),
    };
    ctx.env.insert(plan.auc, Value::Float(auc));
    Some(Ok(()))
}

fn stmt_let(s: &hir::Stmt) -> Option<(LocalId, &hir::Expr)> {
    let hir::Stmt::Let { local, init } = s else {
        return None;
    };
    Some((local.id, init))
}

/// `for var in range(0, int(std.iter.len(scores)))`.
fn for_len_local(iter: &hir::ForIter) -> Option<LocalId> {
    let hir::ForIter::Range {
        start,
        end,
        inclusive: false,
    } = iter
    else {
        return None;
    };
    if int_lit(start) != Some(0) {
        return None;
    }
    let [inner] = call(end, "std::math::to_int")? else {
        return None;
    };
    let [v] = call(inner, "std::iter::len")? else {
        return None;
    };
    local(v)
}

fn indexed_by_var(e: &hir::Expr, var: LocalId) -> Option<LocalId> {
    let ExprKind::Index { base, index } = &e.kind else {
        return None;
    };
    if local(index) != Some(var) {
        return None;
    }
    local(base)
}

pub(super) struct F1Plan {
    scores: LocalId,
    labels: LocalId,
    threshold: f64,
    tp: LocalId,
    fp: LocalId,
    fn_: LocalId,
}

/// Recognises the F1 confusion-counting loop over `scores[i] >= threshold` and `labels[i]`.
pub(super) fn f1_plan(e: &hir::Expr) -> Option<F1Plan> {
    let ExprKind::For { var, iter, body } = &e.kind else {
        return None;
    };
    let scores = for_len_local(iter)?;
    let [s0, s1] = body.stmts.as_slice() else {
        return None;
    };
    let hir::Stmt::Let {
        local: pred,
        init: pred_init,
    } = s0
    else {
        return None;
    };
    let threshold = pred_threshold(pred_init, scores, var.id)?;
    let hir::Stmt::Expr(hir::Expr {
        kind:
            ExprKind::If {
                cond,
                then,
                otherwise: Some(else1),
            },
        ..
    }) = s1
    else {
        return None;
    };
    let (tp, labels, fp, fn_) = f1_counters(cond, then, else1, pred.id, var.id)?;
    Some(F1Plan {
        scores,
        labels,
        threshold,
        tp,
        fp,
        fn_,
    })
}

fn pred_threshold(e: &hir::Expr, scores: LocalId, var: LocalId) -> Option<f64> {
    let inner = match &e.kind {
        ExprKind::Call { callee, args } if args.len() == 1 => {
            let is_to_int = match &callee.kind {
                ExprKind::Extern(p) => p.joined() == "std::math::to_int",
                ExprKind::Fn(name) => name == "to_int",
                _ => false,
            };
            if is_to_int { &args[0] } else { e }
        }
        _ => e,
    };
    let ExprKind::Binary {
        op: BinOp::GtEq,
        lhs,
        rhs,
    } = &inner.kind
    else {
        return None;
    };
    if indexed_by_var(lhs, var) != Some(scores) {
        return None;
    }
    float_lit(rhs)
}

/// `(pred == 1 and labels[i] == 1)`, returning `labels_local`.
fn f1_cond_eq(cond: &hir::Expr, pred: LocalId, var: LocalId) -> Option<LocalId> {
    let ExprKind::Binary {
        op: BinOp::And,
        lhs,
        rhs,
    } = &cond.kind
    else {
        return None;
    };
    let label_cmp = match (is_eq_int(lhs, pred, 1), is_eq_int(rhs, pred, 1)) {
        (true, false) => rhs.as_ref(),
        (false, true) => lhs.as_ref(),
        _ => return None,
    };
    let ExprKind::Binary {
        op: BinOp::Eq,
        lhs: l_lhs,
        rhs: l_rhs,
    } = &label_cmp.kind
    else {
        return None;
    };
    if let Some(labels) = indexed_by_var(l_lhs, var)
        && int_lit(l_rhs) == Some(1)
    {
        return Some(labels);
    }
    if let Some(labels) = indexed_by_var(l_rhs, var)
        && int_lit(l_lhs) == Some(1)
    {
        return Some(labels);
    }
    None
}

fn is_eq_int(e: &hir::Expr, id: LocalId, n: i64) -> bool {
    let ExprKind::Binary {
        op: BinOp::Eq,
        lhs,
        rhs,
    } = &e.kind
    else {
        return false;
    };
    (local(lhs) == Some(id) && int_lit(rhs) == Some(n))
        || (local(rhs) == Some(id) && int_lit(lhs) == Some(n))
}

fn increment_stmt(s: &hir::Stmt, counter: LocalId) -> bool {
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::Assign { place, value },
        ..
    }) = s
    else {
        return false;
    };
    if !place.projs.is_empty() || place.local != counter {
        return false;
    }
    let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
    } = &value.kind
    else {
        return false;
    };
    (local(lhs) == Some(counter) && int_lit(rhs) == Some(1))
        || (local(rhs) == Some(counter) && int_lit(lhs) == Some(1))
}

#[allow(dead_code)]
fn inc_block(b: &hir::Block, counter: LocalId) -> bool {
    b.tail.is_none() && b.stmts.len() == 1 && increment_stmt(&b.stmts[0], counter)
}

fn f1_counters(
    cond: &hir::Expr,
    then: &hir::Block,
    else1: &hir::Expr,
    pred: LocalId,
    var: LocalId,
) -> Option<(LocalId, LocalId, LocalId, LocalId)> {
    let labels = f1_cond_eq(cond, pred, var)?;
    let [tp_stmt] = then.stmts.as_slice() else {
        return None;
    };
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::Assign { place: tp, .. },
        ..
    }) = tp_stmt
    else {
        return None;
    };
    if !place_is_local(tp) || !increment_stmt(tp_stmt, tp.local) {
        return None;
    }
    let else1 = match &else1.kind {
        ExprKind::Block(b) if b.stmts.is_empty() => b.tail.as_deref()?,
        _ => else1,
    };
    let ExprKind::If {
        cond: cond2,
        then: then2,
        otherwise: Some(else2),
    } = &else1.kind
    else {
        return None;
    };
    let ExprKind::Binary {
        op: BinOp::And,
        lhs,
        rhs,
    } = &cond2.kind
    else {
        return None;
    };
    let label_eq = if is_eq_int(lhs, pred, 1) {
        rhs.as_ref()
    } else {
        lhs.as_ref()
    };
    let ExprKind::Binary {
        op: BinOp::Eq,
        lhs: ll,
        rhs: lr,
    } = &label_eq.kind
    else {
        return None;
    };
    if !((indexed_by_var(ll, var) == Some(labels) && int_lit(lr) == Some(0))
        || (indexed_by_var(lr, var) == Some(labels) && int_lit(ll) == Some(0)))
    {
        return None;
    }
    let [fp_stmt] = then2.stmts.as_slice() else {
        return None;
    };
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::Assign { place: fp, .. },
        ..
    }) = fp_stmt
    else {
        return None;
    };
    if !place_is_local(fp) || !increment_stmt(fp_stmt, fp.local) {
        return None;
    }
    let else2 = match &else2.kind {
        ExprKind::Block(b) if b.stmts.is_empty() => b.tail.as_deref()?,
        _ => else2.as_ref(),
    };
    let ExprKind::If {
        cond: cond3,
        then: then3,
        otherwise: None,
    } = &else2.kind
    else {
        return None;
    };
    if !is_eq_int(cond3, pred, 0) {
        return None;
    }
    let [fn_stmt] = then3.stmts.as_slice() else {
        return None;
    };
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::Assign { place: fn_, .. },
        ..
    }) = fn_stmt
    else {
        return None;
    };
    if !place_is_local(fn_) || !increment_stmt(fn_stmt, fn_.local) {
        return None;
    }
    Some((tp.local, labels, fp.local, fn_.local))
}

/// Compile-time constant f64 arithmetic (`1.0 - 1e-15`, literals).
fn const_f64(e: &hir::Expr) -> Option<f64> {
    if let Some(x) = float_lit(e) {
        return Some(x);
    }
    let ExprKind::Binary { op, lhs, rhs } = &e.kind else {
        return None;
    };
    let (a, b) = (const_f64(lhs)?, const_f64(rhs)?);
    Some(match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        _ => return None,
    })
}

fn place_is_local(p: &hir::Place) -> bool {
    p.projs.is_empty()
}

pub(super) fn run_f1_loop(plan: &F1Plan, it: &Interp, ctx: &mut Ctx) -> Option<Result<(), Ctrl>> {
    if !hooks_off(it) {
        return None;
    }
    for id in [plan.tp, plan.fp, plan.fn_] {
        if !matches!(ctx.env.get(&id), Some(Value::Int(_))) {
            return None;
        }
    }
    let scores = compact_scores(ctx.env.get(&plan.scores)?)?;
    let labels = compact_labels(ctx.env.get(&plan.labels)?)?;
    if scores.len() != labels.len() {
        return None;
    }
    let (tp, fp, fn_) = crate::metrics::f1_counts(&scores, &labels, plan.threshold);
    ctx.env.insert(plan.tp, Value::Int(tp));
    ctx.env.insert(plan.fp, Value::Int(fp));
    ctx.env.insert(plan.fn_, Value::Int(fn_));
    Some(Ok(()))
}

pub(super) struct LogLossPlan {
    scores: LocalId,
    labels: LocalId,
    loss: LocalId,
    eps: f64,
    upper: f64,
}

/// Recognises the clipped log-loss accumulation loop:
/// `p = min(max(scores[i], eps), upper); if labels[i] == 1: loss -= ln(p) else: loss -= ln(1-p)`.
pub(super) fn log_loss_plan(e: &hir::Expr) -> Option<LogLossPlan> {
    let ExprKind::For { var, iter, body } = &e.kind else {
        return None;
    };
    let scores = for_len_local(iter)?;
    let [s0, s1] = body.stmts.as_slice() else {
        return None;
    };
    let hir::Stmt::Let {
        local: p,
        init: p_init,
    } = s0
    else {
        return None;
    };
    let [max_expr, upper_expr] = call(p_init, "std::math::min")? else {
        return None;
    };
    let upper = const_f64(upper_expr)?;
    let [max_arg, eps_expr] = call(max_expr, "std::math::max")? else {
        return None;
    };
    let eps = float_lit(eps_expr)?;
    if indexed_by_var(max_arg, var.id) != Some(scores) {
        return None;
    }
    let hir::Stmt::Expr(hir::Expr {
        kind:
            ExprKind::If {
                cond,
                then,
                otherwise: Some(otherwise),
            },
        ..
    }) = s1
    else {
        return None;
    };
    let ExprKind::Binary {
        op: BinOp::Eq,
        lhs,
        rhs,
    } = &cond.kind
    else {
        return None;
    };
    let labels = match (
        indexed_by_var(lhs, var.id).and_then(|v| int_lit(rhs).map(|n| (v, n))),
        indexed_by_var(rhs, var.id).and_then(|v| int_lit(lhs).map(|n| (v, n))),
    ) {
        (Some((v, 1)), None) | (None, Some((v, 1))) => v,
        _ => return None,
    };
    let loss = log_loss_assign(then, p.id)?;
    let ExprKind::Block(otherwise_block) = &otherwise.kind else {
        return None;
    };
    if log_loss_assign(otherwise_block, p.id)? != loss {
        return None;
    }
    Some(LogLossPlan {
        scores,
        labels,
        loss,
        eps,
        upper,
    })
}

fn log_loss_assign(b: &hir::Block, p: LocalId) -> Option<LocalId> {
    let [
        hir::Stmt::Expr(hir::Expr {
            kind: ExprKind::Assign { place, value },
            ..
        }),
    ] = b.stmts.as_slice()
    else {
        return None;
    };
    if !place_is_local(place) || b.tail.is_some() {
        return None;
    }
    let ExprKind::Binary {
        op: BinOp::Sub,
        lhs,
        rhs,
    } = &value.kind
    else {
        return None;
    };
    let [ln_arg] = call(rhs, "std::math::ln")? else {
        return None;
    };
    if local(lhs) != Some(place.local) {
        return None;
    }
    if local(ln_arg) == Some(p) {
        return Some(place.local);
    }
    let ExprKind::Binary {
        op: BinOp::Sub,
        lhs: one,
        rhs,
    } = &ln_arg.kind
    else {
        return None;
    };
    if float_lit(one) == Some(1.0) && local(rhs) == Some(p) {
        Some(place.local)
    } else {
        None
    }
}

pub(super) fn run_log_loss_loop(
    plan: &LogLossPlan,
    it: &Interp,
    ctx: &mut Ctx,
) -> Option<Result<(), Ctrl>> {
    if !hooks_off(it) || !matches!(ctx.env.get(&plan.loss), Some(Value::Float(_))) {
        return None;
    }
    let scores = compact_scores(ctx.env.get(&plan.scores)?)?;
    let labels = compact_labels(ctx.env.get(&plan.labels)?)?;
    if scores.len() != labels.len() {
        return None;
    }
    let total = crate::metrics::log_loss_terms(&scores, &labels, plan.eps, plan.upper);
    let Value::Float(prev) = ctx.env.get(&plan.loss)? else {
        return None;
    };
    ctx.env.insert(plan.loss, Value::Float(prev + total));
    Some(Ok(()))
}
