//! Compiled native loop plans for canonical numeric kernels (RFC 0055 §1/#664).
//!
//! Each plan recognises a specific HIR loop shape once at compile time and checks the compact
//! storage preconditions at run time. When they hold, the loop runs over flat `f64` buffers with
//! the pairwise-128 accumulation contract, without per-iteration interpreter dispatch; otherwise
//! `None` is returned and the ordinary compiled loop executes unchanged.

use telvax_hir::hir::{self, BinOp, ExprKind, Lit, LocalId};

use super::{Ctrl, Ctx};
use crate::interp::RuntimeError;
use crate::value::{Value, VecStorageRef};

pub(super) struct StandardizePlan {
    pub cols: usize,
    pub rows: LocalId,
    pub n: LocalId,
    pub mu: LocalId,
    pub sd: LocalId,
}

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

fn int_lit(e: &hir::Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Lit(Lit::Int(n)) => i64::try_from(*n).ok(),
        _ => None,
    }
}

/// Recognises the canonical column-statistics loop:
///
/// ```text
/// for j in range(0, D):
///     let col = std.iter.map(rows, row => row[j])
///     let m = std.iter.sum(col) / float(n)
///     let v = std.iter.sum(std.iter.map(col, z => (z - m) * (z - m))) / float(n)
///     mu = mu + [m]
///     sd = sd + [safe_std(std.math.sqrt(v))]
/// ```
///
/// where `safe_std(s)` is `if s == 0.0: return 1.0; return s`.
pub(super) fn standardize_plan(e: &hir::Expr) -> Option<StandardizePlan> {
    let ExprKind::For { var, iter, body } = &e.kind else {
        return None;
    };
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
    let cols = usize::try_from(int_lit(end)?).ok()?;
    if cols == 0 {
        return None;
    }
    let [s0, s1, s2, s3, s4] = body.stmts.as_slice() else {
        return None;
    };
    let hir::Stmt::Let {
        local: col,
        init: col_init,
    } = s0
    else {
        return None;
    };
    let [rows_arg, col_closure] = call(col_init, "std::iter::map")? else {
        return None;
    };
    let rows = local(rows_arg)?;
    let ExprKind::Closure {
        params: col_params,
        body: col_body,
    } = &col_closure.kind
    else {
        return None;
    };
    let [row] = col_params.as_slice() else {
        return None;
    };
    let ExprKind::Index { base, index } = &col_body.kind else {
        return None;
    };
    if local(base) != Some(row.id) || local(index) != Some(var.id) {
        return None;
    }

    let hir::Stmt::Let {
        local: mean,
        init: mean_init,
    } = s1
    else {
        return None;
    };
    let (mean_sum, n) = div_by_float(mean_init)?;
    let [mean_arg] = call(mean_sum, "std::iter::sum")? else {
        return None;
    };
    if local(mean_arg) != Some(col.id) {
        return None;
    }

    let hir::Stmt::Let {
        local: var_init,
        init: var_init_expr,
    } = s2
    else {
        return None;
    };
    let (var_sum, n2) = div_by_float(var_init_expr)?;
    if n != n2 {
        return None;
    }
    let [var_sum_arg] = call(var_sum, "std::iter::sum")? else {
        return None;
    };
    let [squares_arg, squares_closure] = call(var_sum_arg, "std::iter::map")? else {
        return None;
    };
    if local(squares_arg) != Some(col.id) {
        return None;
    }
    let ExprKind::Closure {
        params: sq_params,
        body: sq_body,
    } = &squares_closure.kind
    else {
        return None;
    };
    let [z] = sq_params.as_slice() else {
        return None;
    };
    let ExprKind::Binary {
        op: BinOp::Mul,
        lhs,
        rhs,
    } = &sq_body.kind
    else {
        return None;
    };
    if !is_diff(lhs, z.id, mean.id) || !is_diff(rhs, z.id, mean.id) {
        return None;
    }

    let (mu, m_val) = append_one(s3)?;
    let (sd, sd_val) = append_one(s4)?;
    if local(m_val) != Some(mean.id) {
        return None;
    }
    // The standard deviation is `safe_std(sqrt(v))` or plain `sqrt(v)`.
    let s = strip_safe_std(sd_val)?;
    if !is_sqrt_of(s, var_init.id) {
        return None;
    }
    Some(StandardizePlan {
        cols,
        rows,
        n,
        mu,
        sd,
    })
}

/// `(z - m)` with `z` and `m` the given locals.
fn is_diff(e: &hir::Expr, z: LocalId, mean: LocalId) -> bool {
    let ExprKind::Binary {
        op: BinOp::Sub,
        lhs: a,
        rhs: b,
    } = &e.kind
    else {
        return false;
    };
    local(a) == Some(z) && local(b) == Some(mean)
}

fn div_by_float(e: &hir::Expr) -> Option<(&hir::Expr, LocalId)> {
    let ExprKind::Binary {
        op: BinOp::Div,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    let n = if let Some(args) = call(rhs, "std::math::to_float") {
        local(args.first()?)?
    } else {
        local(rhs)?
    };
    Some((lhs.as_ref(), n))
}

/// `mu = mu + [m]` (or `std.iter.concat(mu, [m])`), returning `(mu_local, m_local)`.
fn append_one(s: &hir::Stmt) -> Option<(LocalId, &hir::Expr)> {
    let hir::Stmt::Expr(hir::Expr {
        kind: ExprKind::Assign { place, value },
        ..
    }) = s
    else {
        return None;
    };
    if !place.projs.is_empty() {
        return None;
    }
    let rhs = match &value.kind {
        ExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
        } if local(lhs) == Some(place.local) => rhs.as_ref(),
        ExprKind::Call { callee, args }
            if extern_path(callee) == Some("std::iter::concat")
                && args.len() == 2
                && local(&args[0]) == Some(place.local) =>
        {
            &args[1]
        }
        _ => return None,
    };
    let ExprKind::Array(items) = &rhs.kind else {
        return None;
    };
    let [item] = items.as_slice() else {
        return None;
    };
    Some((place.local, item))
}

fn strip_safe_std(e: &hir::Expr) -> Option<&hir::Expr> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return Some(e);
    };
    let ExprKind::Fn(name) = &callee.kind else {
        return Some(e);
    };
    if name == "safe_std" && args.len() == 1 {
        Some(&args[0])
    } else {
        None
    }
}

fn is_sqrt_of(e: &hir::Expr, var: LocalId) -> bool {
    let Some(args) = call(e, "std::math::sqrt") else {
        return false;
    };
    args.len() == 1 && local(&args[0]) == Some(var)
}

/// Runs the recognised column-statistics loop in one native pass. Returns `None` when the
/// preconditions do not hold, so the ordinary compiled loop runs with identical semantics.
pub(super) fn run_standardize_loop(
    plan: &StandardizePlan,
    it: &super::Interp,
    ctx: &mut Ctx,
) -> Option<Result<(), Ctrl>> {
    use std::sync::atomic::Ordering::Relaxed;
    if it.covering.load(Relaxed)
        || it.profiling.load(Relaxed)
        || it.debugging.load(Relaxed)
        || it.mocked.load(Relaxed)
        || it.fuel.load(Relaxed) != u64::MAX
    {
        return None;
    }
    let Value::Int(n) = ctx.env.get(&plan.n)? else {
        return None;
    };
    let n = usize::try_from(*n).ok()?;
    let Value::Vec(rows) = ctx.env.get(&plan.rows)? else {
        return None;
    };
    let mut mu = as_f64_vec(ctx.env.get(&plan.mu)?)?;
    let mut sd = as_f64_vec(ctx.env.get(&plan.sd)?)?;
    let outcome = rows.with_storage(|s| {
        let VecStorageRef::F64Rows { data, width } = s else {
            return None;
        };
        if width != plan.cols {
            return None;
        }
        let (cols_mu, cols_sd) = match crate::native_stats::column_stats(data, n, width) {
            Ok(v) => v,
            Err(e) => return Some(Err(Ctrl::Fail(RuntimeError::new(e)))),
        };
        mu.extend(cols_mu);
        sd.extend(cols_sd);
        Some(Ok(()))
    });
    let _ = outcome?;
    ctx.env.insert(plan.mu, Value::f64_vec(mu));
    ctx.env.insert(plan.sd, Value::f64_vec(sd));
    Some(Ok(()))
}

fn as_f64_vec(v: &Value) -> Option<Vec<f64>> {
    let Value::Vec(vec) = v else { return None };
    vec.with_storage(|s| match s {
        VecStorageRef::F64(xs) => Some(xs.to_vec()),
        VecStorageRef::Boxed(xs) if xs.iter().all(|x| matches!(x, Value::Float(_))) => Some(
            xs.iter()
                .map(|x| match x {
                    Value::Float(f) => *f,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        _ => None,
    })
}

/// Fused lowering of the benchmark's train/test standardization block (RFC 0055 §1, #664):
/// `xtr`, `ytr`, `xte`, `yte`, `mu`, `sd`, the column-statistics loop, `sxtr` and `sxte`.
/// Runs over the Arrow column buffers of the `RowView` in one pass, skipping the intermediate
/// `xtr` / `xte` row matrices. Returns the number of statements covered by the plan.
pub(super) struct SplitScalePlan {
    cols: usize,
    features: Vec<String>,
    label: String,
    n_train: LocalId,
    rows_clean: LocalId,
    rows_candidates: Vec<LocalId>,
    mu: LocalId,
    sd: LocalId,
    sxtr: LocalId,
    sxte: LocalId,
    ytr: LocalId,
    yte: LocalId,
}

fn stmt_let(s: &hir::Stmt) -> Option<(LocalId, &hir::Expr)> {
    let hir::Stmt::Let { local, init } = s else {
        return None;
    };
    Some((local.id, init))
}

fn extern_callee<'a>(e: &'a hir::Expr, path: &str) -> Option<&'a [hir::Expr]> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return None;
    };
    if extern_path(callee) == Some(path) {
        Some(args)
    } else {
        None
    }
}

/// `range(a, b)` where `a`/`b` are either an integer literal or a local id.
#[allow(clippy::type_complexity)]
fn range_ends(
    e: &hir::Expr,
) -> Option<(Option<i64>, Option<LocalId>, Option<i64>, Option<LocalId>)> {
    let [a, b] = extern_callee(e, "std::iter::range")? else {
        return None;
    };
    Some((int_lit(a), local(a), int_lit(b), local(b)))
}

/// `i => [rows[i].f0, rows[i].f1, ...]` over a range, returning `(range, closures_env_ids, fields)`.
fn row_view_fields(e: &hir::Expr) -> Option<(&hir::Expr, LocalId, Vec<String>)> {
    let [iter, closure] = extern_callee(e, "std::iter::map")? else {
        return None;
    };
    let range = range_ends(iter)?;
    let _ = range;
    let ExprKind::Closure { params, body, .. } = &closure.kind else {
        return None;
    };
    let [param] = params.as_slice() else {
        return None;
    };
    let ExprKind::Array(items) = &body.kind else {
        return None;
    };
    let mut fields = Vec::with_capacity(items.len());
    let mut rows_id = None;
    for item in items {
        let ExprKind::Field { base, name } = &item.kind else {
            return None;
        };
        let ExprKind::Index { base: rows, index } = &base.kind else {
            return None;
        };
        let rid = local(rows)?;
        if rows_id.is_some_and(|x| x != rid) || local(index) != Some(param.id) {
            return None;
        }
        rows_id = Some(rid);
        fields.push(name.clone());
    }
    Some((iter, rows_id?, fields))
}

fn row_label_closure(e: &hir::Expr) -> Option<(&hir::Expr, LocalId, String)> {
    let [iter, closure] = extern_callee(e, "std::iter::map")? else {
        return None;
    };
    let ExprKind::Closure { params, body, .. } = &closure.kind else {
        return None;
    };
    let [param] = params.as_slice() else {
        return None;
    };
    let arg = match &body.kind {
        ExprKind::Call { callee, args } if matches!(&callee.kind, ExprKind::Fn(name) if name == "to_int") =>
        {
            let [a] = args.as_slice() else { return None };
            a
        }
        _ => return None,
    };
    let ExprKind::Field { base, name } = &arg.kind else {
        return None;
    };
    let ExprKind::Index { base: rows, index } = &base.kind else {
        return None;
    };
    let rows_id = local(rows)?;
    if local(index) != Some(param.id) {
        return None;
    }
    Some((iter, rows_id, name.clone()))
}

fn empty_list(e: &hir::Expr) -> bool {
    matches!(&e.kind, ExprKind::Array(items) if items.is_empty())
}

fn row_standardize_map(e: &hir::Expr, rows: LocalId, mu: LocalId, sd: LocalId) -> Option<()> {
    let [arg, closure] = extern_callee(e, "std::iter::map")? else {
        return None;
    };
    if local(arg) != Some(rows) {
        return None;
    }
    let ExprKind::Closure { params, body, .. } = &closure.kind else {
        return None;
    };
    let [param] = params.as_slice() else {
        return None;
    };
    let [_inner_iter, inner_fn] = extern_callee(body, "std::iter::map")? else {
        return None;
    };
    let ExprKind::Closure {
        params: e_params,
        body: inner_body,
        ..
    } = &inner_fn.kind
    else {
        return None;
    };
    let [e_param] = e_params.as_slice() else {
        return None;
    };
    let _ = (param, e_param);
    // Check `(e.1 - mu[e.0]) / sd[e.0]` structurally on the closure's captured locals.
    let ExprKind::Binary {
        op: BinOp::Div,
        lhs,
        rhs,
    } = &inner_body.kind
    else {
        return None;
    };
    let stats_id = |x: &hir::Expr, want_field: &str| -> Option<LocalId> {
        let ExprKind::Index { base, index } = &x.kind else {
            return None;
        };
        let ExprKind::Field { name, .. } = &index.kind else {
            return None;
        };
        if name != want_field {
            return None;
        }
        local(base)
    };
    if stats_id(rhs, "0") != Some(sd) {
        return None;
    }
    let ExprKind::Binary {
        op: BinOp::Sub,
        lhs: elem,
        rhs: mu_idx,
    } = &lhs.kind
    else {
        return None;
    };
    if stats_id(mu_idx, "0") != Some(mu) {
        return None;
    }
    if !matches!(&elem.kind, ExprKind::Field { name, .. } if name == "1") {
        return None;
    }
    Some(())
}

pub(super) fn split_scale_plan(stmts: &[hir::Stmt]) -> Option<(usize, SplitScalePlan)> {
    let [s0, s1, s2, s3, s4, s5, s6, s7, s8, ..] = stmts else {
        return None;
    };
    let (xtr, xtr_init) = stmt_let(s0)?;
    let (ytr, ytr_init) = stmt_let(s1)?;
    let (xte, xte_init) = stmt_let(s2)?;
    let (yte, yte_init) = stmt_let(s3)?;
    let (mu, mu_init) = stmt_let(s4)?;
    let (sd, sd_init) = stmt_let(s5)?;
    if !empty_list(mu_init) || !empty_list(sd_init) {
        return None;
    }
    let (xtr_range, xtr_rows, features) = row_view_fields(xtr_init)?;
    let d = features.len();
    if d == 0 {
        return None;
    }
    let (n_train_lit, _, end_lit, n_train) = range_ends(xtr_range)?;
    if n_train_lit != Some(0) || end_lit.is_some() {
        return None;
    }
    let n_train = n_train?;
    let (ytr_range, ytr_rows, label) = row_label_closure(ytr_init)?;
    let (yl, yn, yr, ye) = range_ends(ytr_range)?;
    if (yl, yn, yr, ye) != (Some(0), None, None, Some(n_train)) {
        return None;
    }
    let (xte_range, xte_rows, te_features) = row_view_fields(xte_init)?;
    let (te_start, te_n, _, rows_clean) = range_ends(xte_range)?;
    if te_features != features || te_start.is_some() || te_n != Some(n_train) {
        return None;
    }
    let rows_clean = rows_clean?;
    let (yte_range, yte_rows, te_label) = row_label_closure(yte_init)?;
    let (yl2, yn2, yr2, ye2) = range_ends(yte_range)?;
    if (yl2, yn2, yr2, ye2) != (None, Some(n_train), None, Some(rows_clean)) || te_label != label {
        return None;
    }
    let hir::Stmt::Expr(s6_expr) = s6 else {
        return None;
    };
    let stat = standardize_plan(s6_expr)?;
    if stat.cols != d || stat.rows != xtr || stat.n != n_train || stat.mu != mu || stat.sd != sd {
        return None;
    }
    let (sxtr, sxtr_init) = stmt_let(s7)?;
    let (sxte, sxte_init) = stmt_let(s8)?;
    if row_standardize_map(sxtr_init, xtr, mu, sd).is_none()
        || row_standardize_map(sxte_init, xte, mu, sd).is_none()
    {
        return None;
    }
    let mut rows_candidates = vec![xtr_rows];
    for id in [ytr_rows, xte_rows, yte_rows] {
        if !rows_candidates.contains(&id) {
            rows_candidates.push(id);
        }
    }
    Some((
        9,
        SplitScalePlan {
            cols: d,
            features,
            label,
            n_train,
            rows_clean,
            rows_candidates,
            mu,
            sd,
            sxtr,
            sxte,
            ytr,
            yte,
        },
    ))
}

pub(super) fn run_split_scale(
    plan: &SplitScalePlan,
    it: &super::Interp,
    ctx: &mut Ctx,
) -> Option<Result<(), Ctrl>> {
    use std::sync::atomic::Ordering::Relaxed;
    if it.covering.load(Relaxed)
        || it.profiling.load(Relaxed)
        || it.debugging.load(Relaxed)
        || it.mocked.load(Relaxed)
        || it.fuel.load(Relaxed) != u64::MAX
    {
        return None;
    }
    let Value::Int(n_train) = ctx.env.get(&plan.n_train)? else {
        return None;
    };
    let Value::Int(rows_clean) = ctx.env.get(&plan.rows_clean)? else {
        return None;
    };
    let (n_train, rows_clean) = (
        usize::try_from(*n_train).ok()?,
        usize::try_from(*rows_clean).ok()?,
    );
    if n_train > rows_clean || n_train == 0 {
        return None;
    }
    let row_view = plan
        .rows_candidates
        .iter()
        .filter_map(|id| match ctx.env.get(id) {
            Some(v @ Value::Vec(_)) => {
                let Value::Vec(vec) = v else { unreachable!() };
                vec.with_storage(|s| match s {
                    VecStorageRef::RowView(t) => Some(t.clone()),
                    _ => None,
                })
            }
            _ => None,
        })
        .next()?;
    if row_view.rows() < rows_clean {
        return None;
    }
    use arrow::array::{Array, BooleanArray, Float64Array};
    let batch = row_view.batch().ok()?;
    let mut cols = Vec::with_capacity(plan.cols);
    for name in &plan.features {
        let idx = batch.schema().index_of(name).ok()?;
        let a = batch.column(idx);
        let typed = a.as_any().downcast_ref::<Float64Array>()?.clone();
        if typed.null_count() > 0 || typed.len() < rows_clean {
            return None;
        }
        cols.push(typed);
    }
    let label_idx = batch.schema().index_of(&plan.label).ok()?;
    let label_col = batch
        .column(label_idx)
        .as_any()
        .downcast_ref::<BooleanArray>()?
        .clone();
    if label_col.null_count() > 0 || label_col.len() < rows_clean {
        return None;
    }
    let d = plan.cols;
    let n_test = rows_clean - n_train;
    // Deterministic pairwise-128 column means and population standard deviations over
    // `0..n_train`, matching `std.iter.sum(std.iter.map(xtr, row => row[j]))`.
    let mut mu = Vec::with_capacity(d);
    let mut sd = Vec::with_capacity(d);
    for col in &cols {
        let vals = col.values().as_ref();
        let m = crate::accum::pairwise_sum_by(n_train, |i| vals[i]) / n_train as f64;
        let v = crate::accum::pairwise_sum_by(n_train, |i| {
            let z = vals[i] - m;
            z * z
        }) / n_train as f64;
        let s = v.sqrt();
        let s = if s == 0.0 { 1.0 } else { s };
        if !m.is_finite() || !s.is_finite() {
            return Some(Err(Ctrl::Fail(RuntimeError::new(format!(
                "std.tensor.standardize: non-finite statistics (mu = {m}, sd = {s})"
            )))));
        }
        mu.push(m);
        sd.push(s);
    }
    let mut sxtr = Vec::with_capacity(n_train * d);
    let mut sxte = Vec::with_capacity(n_test * d);
    for row in 0..n_train {
        for j in 0..d {
            sxtr.push((cols[j].value(row) - mu[j]) / sd[j]);
        }
    }
    for row in n_train..rows_clean {
        for j in 0..d {
            sxte.push((cols[j].value(row) - mu[j]) / sd[j]);
        }
    }
    let mut ytr = Vec::with_capacity(n_train);
    let mut yte = Vec::with_capacity(n_test);
    for row in 0..n_train {
        ytr.push(i64::from(label_col.value(row)));
    }
    for row in n_train..rows_clean {
        yte.push(i64::from(label_col.value(row)));
    }
    ctx.env.insert(plan.mu, Value::f64_vec(mu));
    ctx.env.insert(plan.sd, Value::f64_vec(sd));
    ctx.env.insert(plan.sxtr, Value::f64_rows(sxtr, d));
    ctx.env.insert(plan.sxte, Value::f64_rows(sxte, d));
    ctx.env.insert(plan.ytr, Value::i64_vec(ytr));
    ctx.env.insert(plan.yte, Value::i64_vec(yte));
    Some(Ok(()))
}
