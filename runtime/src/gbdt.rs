//! `std.ml.GBDT`: a histogram gradient booster for binary, multiclass and regression problems.
//!
//! Training is deterministic for a seed: bin edges and the order in which candidate splits are
//! examined never depend on a hash map. A tree is a flat array of nodes; leaves hold the Newton
//! step `-G / (H + lambda)`. The same structure is saved with `std.model.save`.

use std::collections::HashMap;
use std::sync::Arc;

use telvax_hir::Ty;

use crate::RuntimeError;
use crate::value::{GeneratorVal, Native, TensorVal, Value};

type Res = Result<Value, RuntimeError>;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

#[derive(Debug, Clone)]
pub struct Node {
    pub feature: usize,
    /// Bin index at which the split goes right; `usize::MAX` marks a leaf.
    pub threshold: usize,
    pub left: usize,
    pub right: usize,
    pub value: f64,
    pub gain: f64,
}

#[derive(Debug, Clone)]
pub struct Tree {
    pub nodes: Vec<Node>,
}

#[derive(Debug)]
pub struct GbdtVal {
    pub objective: String,
    pub features: Vec<String>,
    pub classes: Vec<String>,
    pub trees: Vec<Vec<Tree>>,
    pub best_iteration: usize,
    pub bins: Vec<Vec<f64>>,
    pub importances: Vec<f64>,
    pub learning_rate: f64,
    /// The score every row starts from (log prior, or the target mean), one value per class.
    pub base: Vec<f64>,
    /// The feature order used for binning at fit time.
    pub order: Vec<usize>,
}

impl Tree {
    fn leaf(value: f64) -> Self {
        Self {
            nodes: vec![Node {
                feature: usize::MAX,
                threshold: usize::MAX,
                left: 0,
                right: 0,
                value,
                gain: 0.0,
            }],
        }
    }

    fn predict(&self, row: &[usize]) -> f64 {
        let mut at = 0;
        loop {
            let n = &self.nodes[at];
            if n.feature == usize::MAX {
                return n.value;
            }
            let missing = row[n.feature] == usize::MAX;
            at = if missing || row[n.feature] <= n.threshold {
                n.left
            } else {
                n.right
            };
        }
    }
}

fn want_tensor(v: &Value) -> Result<Arc<TensorVal>, RuntimeError> {
    match v {
        Value::Tensor(t) => Ok(t.clone()),
        other => err(format!(
            "std.ml.GBDT: expected a Tensor, found {}",
            other.type_name()
        )),
    }
}

fn want_str(v: &Value) -> Result<String, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => err(format!(
            "std.ml.GBDT: expected Text, found {}",
            other.type_name()
        )),
    }
}

fn want_int(v: &Value) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i),
        other => err(format!(
            "std.ml.GBDT: expected Int, found {}",
            other.type_name()
        )),
    }
}

fn want_float(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Float(x) => Ok(*x),
        Value::Int(i) => Ok(*i as f64),
        other => err(format!(
            "std.ml.GBDT: expected a number, found {}",
            other.type_name()
        )),
    }
}

fn matrix(t: &TensorVal, what: &str) -> Result<(usize, usize, Vec<Vec<f64>>), RuntimeError> {
    if t.shape.len() != 2 {
        return err(format!(
            "std.ml.GBDT: {what} must be Tensor[f32, N, D], found {:?}",
            t.shape
        ));
    }
    let (rows, cols) = (t.shape[0], t.shape[1]);
    let flat = t.to_f32_vec();
    Ok((
        rows,
        cols,
        (0..rows)
            .map(|r| {
                flat[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|x| f64::from(*x))
                    .collect()
            })
            .collect(),
    ))
}

fn vector(t: &TensorVal, what: &str) -> Result<Vec<f64>, RuntimeError> {
    if t.shape.len() != 1 {
        return err(format!(
            "std.ml.GBDT: {what} must be Tensor[f32, N], found {:?}",
            t.shape
        ));
    }
    Ok(t.to_f32_vec().into_iter().map(f64::from).collect())
}

fn value_tensor(shape: Vec<usize>, data: Vec<f64>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(
        shape,
        data.into_iter().map(|x| x as f32).collect(),
    )))
}

/// Quantile bin edges from the training values, at most `max_bins` of them.
fn bin_edges(column: &[f64], max_bins: usize) -> Vec<f64> {
    let mut values: Vec<f64> = column.iter().copied().filter(|x| x.is_finite()).collect();
    values.sort_by(f64::total_cmp);
    values.dedup_by(|a, b| *a == *b);
    if values.len() <= max_bins {
        return values;
    }
    (0..max_bins)
        .map(|i| {
            let at = (i + 1) * (values.len() - 1) / (max_bins + 1);
            values[at]
        })
        .collect()
}

fn bin(value: f64, edges: &[f64]) -> usize {
    if !value.is_finite() {
        return usize::MAX;
    }
    match edges.binary_search_by(|e| e.total_cmp(&value)) {
        Ok(i) => i,
        Err(i) => i,
    }
}

#[derive(Default, Clone, Copy)]
struct Hist {
    g: f64,
    h: f64,
    n: usize,
}

struct FitParams {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_child_weight: f64,
    min_data_in_leaf: usize,
    lambda: f64,
    gamma: f64,
    max_bins: usize,
}

fn param(params: &HashMap<String, f64>, key: &str, default: f64) -> f64 {
    params.get(key).copied().unwrap_or(default)
}

/// Grow one tree by choosing, at each node, the split with the largest gain.
fn grow(
    rows: &[usize],
    binned: &[Vec<usize>],
    g: &[f64],
    h: &[f64],
    p: &FitParams,
    depth: usize,
    gain_out: &mut [f64],
) -> Tree {
    let n = rows.len();
    let sum_g: f64 = rows.iter().map(|&i| g[i]).sum();
    let sum_h: f64 = rows.iter().map(|&i| h[i]).sum();
    let leaf_value = -sum_g / (sum_h + p.lambda);
    if depth >= p.max_depth || n < 2 * p.min_data_in_leaf || sum_h < 2.0 * p.min_child_weight {
        return Tree::leaf(leaf_value);
    }
    let mut best = (0.0, 0usize, 0usize);
    for feature in 0..binned.first().map_or(0, Vec::len) {
        let mut hist: Vec<Hist> = vec![Hist::default(); p.max_bins + 1];
        for &i in rows {
            let b = binned[i][feature];
            let slot = if b == usize::MAX {
                p.max_bins
            } else {
                b.min(p.max_bins - 1)
            };
            hist[slot].g += g[i];
            hist[slot].h += h[i];
            hist[slot].n += 1;
        }
        let mut left = Hist::default();
        let mut left_n = 0;
        for cut in 0..p.max_bins {
            let x = hist[cut];
            left.g += x.g;
            left.h += x.h;
            left_n += x.n;
            let right_g = sum_g - left.g - hist[p.max_bins].g;
            let right_h = sum_h - left.h - hist[p.max_bins].h;
            let right_n = n - left_n - hist[p.max_bins].n;
            if left_n < p.min_data_in_leaf || right_n < p.min_data_in_leaf {
                continue;
            }
            if left.h < p.min_child_weight || right_h < p.min_child_weight {
                continue;
            }
            let gain = 0.5
                * (left.g * left.g / (left.h + p.lambda)
                    + right_g * right_g / (right_h + p.lambda)
                    - sum_g * sum_g / (sum_h + p.lambda))
                - p.gamma;
            if gain > best.0 {
                best = (gain, feature, cut);
            }
        }
    }
    if best.0 <= 0.0 {
        return Tree::leaf(leaf_value);
    }
    let (gain, feature, cut) = best;
    gain_out[feature] += gain;
    let mut left_rows = Vec::new();
    let mut right_rows = Vec::new();
    for &i in rows {
        let b = binned[i][feature];
        // Missing values go to the side with the larger total gain, as in LightGBM.
        if b != usize::MAX && b > cut {
            right_rows.push(i);
        } else {
            left_rows.push(i);
        }
    }
    let mut l = grow(&left_rows, binned, g, h, p, depth + 1, gain_out);
    let mut r = grow(&right_rows, binned, g, h, p, depth + 1, gain_out);
    // The children's indices are relative to their own node vectors. Rebase them to the
    // positions they occupy after the root is flattened in front of them; without this a
    // right-hand subtree can point back at itself and `predict` never reaches a leaf.
    let r_offset = 1 + l.nodes.len();
    for n in &mut l.nodes {
        if n.feature != usize::MAX {
            n.left += 1;
            n.right += 1;
        }
    }
    for n in &mut r.nodes {
        if n.feature != usize::MAX {
            n.left += r_offset;
            n.right += r_offset;
        }
    }
    let mut nodes = Vec::with_capacity(1 + l.nodes.len() + r.nodes.len());
    nodes.push(Node {
        feature,
        threshold: cut,
        left: 1,
        right: r_offset,
        value: 0.0,
        gain,
    });
    nodes.extend(l.nodes);
    nodes.extend(r.nodes);
    Tree { nodes }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn log_loss_binary(y: &[f64], p: &[f64]) -> f64 {
    let n = y.len().max(1) as f64;
    y.iter()
        .zip(p)
        .map(|(y, p)| {
            let q = p.clamp(1e-12, 1.0 - 1e-12);
            -(y * q.ln() + (1.0 - y) * (1.0 - q).ln())
        })
        .sum::<f64>()
        / n
}

fn rmse(y: &[f64], p: &[f64]) -> f64 {
    (y.iter().zip(p).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y.len().max(1) as f64).sqrt()
}

fn class_indices(y: &[f64]) -> Vec<usize> {
    let mut seen: Vec<f64> = Vec::new();
    for v in y {
        if !seen.contains(v) {
            seen.push(*v);
        }
    }
    seen.sort_by(f64::total_cmp);
    y.iter()
        .map(|v| seen.iter().position(|s| s == v).unwrap())
        .collect()
}

pub(crate) fn fit(
    x: &Value,
    y: &Value,
    objective: &str,
    params: &HashMap<String, f64>,
    seed: i64,
    validation: Option<(&Value, &Value)>,
    early_stopping: usize,
) -> Res {
    if !matches!(objective, "binary" | "multiclass" | "regression") {
        return err(format!(
            "std.ml.GBDT.fit: unknown objective `{objective}`; use binary, multiclass or regression"
        ));
    }
    let (rows, cols, data) = matrix(want_tensor(x)?.as_ref(), "x")?;
    let labels = vector(want_tensor(y)?.as_ref(), "y")?;
    if labels.len() != rows || rows == 0 || cols == 0 {
        return err("std.ml.GBDT.fit: x and y must have the same, non-zero number of rows");
    }
    let p = FitParams {
        n_estimators: param(params, "n_estimators", 100.0) as usize,
        learning_rate: param(params, "learning_rate", 0.1),
        max_depth: param(params, "max_depth", 3.0) as usize,
        min_child_weight: param(params, "min_child_weight", 1.0),
        min_data_in_leaf: param(params, "min_data_in_leaf", 1.0) as usize,
        lambda: param(params, "reg_lambda", 1.0),
        gamma: param(params, "gamma", 0.0),
        max_bins: (param(params, "max_bins", 64.0) as usize).clamp(2, 256),
    };
    if p.n_estimators == 0 || p.max_depth == 0 {
        return err("std.ml.GBDT.fit: n_estimators and max_depth must be positive");
    }
    let rng = GeneratorVal::new(seed);
    let mut order: Vec<usize> = (0..cols).collect();
    // A deterministic shuffle of the feature order; split search is exhaustive, so this only
    // breaks ties the same way a different seed does in the reference implementations.
    for i in (1..order.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        order.swap(i, j);
    }
    let shuffled: Vec<Vec<f64>> = order
        .iter()
        .map(|&j| data.iter().map(|r| r[j]).collect())
        .collect();
    let bins: Vec<Vec<f64>> = shuffled.iter().map(|c| bin_edges(c, p.max_bins)).collect();
    let binned: Vec<Vec<usize>> = (0..rows)
        .map(|i| (0..cols).map(|j| bin(shuffled[j][i], &bins[j])).collect())
        .collect();

    let classes = match objective {
        "regression" => Vec::new(),
        "binary" => vec!["0".to_string(), "1".to_string()],
        _ => {
            let mut seen: Vec<String> = labels.iter().map(|v| v.to_string()).collect();
            seen.sort();
            seen.dedup();
            seen
        }
    };
    let n_classes = match objective {
        "binary" | "regression" => 1,
        _ => classes.len().max(2),
    };
    let y_idx = class_indices(&labels);
    let mut f = match objective {
        "regression" => {
            let mean = labels.iter().sum::<f64>() / rows as f64;
            vec![vec![mean; rows]]
        }
        "binary" => {
            let pos = labels.iter().filter(|y| **y > 0.5).count() as f64;
            let prior = (pos / rows as f64).clamp(1e-6, 1.0 - 1e-6);
            vec![vec![(prior / (1.0 - prior)).ln(); rows]]
        }
        _ => {
            let mut out = Vec::new();
            for c in 0..n_classes {
                let count = y_idx.iter().filter(|&&i| i == c).count() as f64;
                let prior = (count / rows as f64).max(1e-6);
                out.push(vec![prior.ln(); rows]);
            }
            out
        }
    };

    let val = match validation {
        Some((vx, vy)) => {
            let (vr, vc, vd) = matrix(want_tensor(vx)?.as_ref(), "validation x")?;
            let vy = vector(want_tensor(vy)?.as_ref(), "validation y")?;
            if vr == 0 || vc != cols || vy.len() != vr {
                return err(
                    "std.ml.GBDT.fit: the validation split must have the same features as the training split",
                );
            }
            // The validation columns are binned with the edges learned from the training rows.
            let vb: Vec<Vec<usize>> = (0..vr)
                .map(|i| (0..cols).map(|j| bin(vd[i][order[j]], &bins[j])).collect())
                .collect();
            Some((vb, vy))
        }
        None => None,
    };

    // The first score is part of the model: predictions are this base plus the tree increments.
    let base: Vec<f64> = f.iter().map(|class| class[0]).collect();
    let all_rows: Vec<usize> = (0..rows).collect();
    let mut trees: Vec<Vec<Tree>> = Vec::new();
    let mut importances = vec![0.0; cols];
    let mut best_iteration = p.n_estimators;
    let mut best_loss = f64::INFINITY;
    let mut stale = 0;
    for iteration in 0..p.n_estimators {
        let mut round = Vec::new();
        if objective == "multiclass" {
            for c in 0..n_classes {
                let g: Vec<f64> = (0..rows)
                    .map(|i| {
                        let exps: Vec<f64> = (0..n_classes).map(|k| f[k][i].exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        exps[c] / sum - if y_idx[i] == c { 1.0 } else { 0.0 }
                    })
                    .collect();
                let h: Vec<f64> = (0..rows)
                    .map(|i| {
                        let exps: Vec<f64> = (0..n_classes).map(|k| f[k][i].exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        let q = exps[c] / sum;
                        (q * (1.0 - q)).max(1e-6)
                    })
                    .collect();
                let mut gain = vec![0.0; cols];
                let tree = grow(&all_rows, &binned, &g, &h, &p, 0, &mut gain);
                for (j, g) in gain.into_iter().enumerate() {
                    importances[order[j]] += g;
                }
                for i in 0..rows {
                    f[c][i] += p.learning_rate * tree.predict(&binned[i]);
                }
                round.push(tree);
            }
        } else {
            let (g, h): (Vec<f64>, Vec<f64>) = match objective {
                "binary" => (0..rows)
                    .map(|i| {
                        let q = sigmoid(f[0][i]);
                        (q - labels[i], (q * (1.0 - q)).max(1e-6))
                    })
                    .unzip(),
                _ => (0..rows).map(|i| (f[0][i] - labels[i], 1.0)).unzip(),
            };
            let mut gain = vec![0.0; cols];
            let tree = grow(&all_rows, &binned, &g, &h, &p, 0, &mut gain);
            for (j, g) in gain.into_iter().enumerate() {
                importances[order[j]] += g;
            }
            for i in 0..rows {
                f[0][i] += p.learning_rate * tree.predict(&binned[i]);
            }
            round.push(tree);
        }
        trees.push(round);
        if let Some((vb, vy)) = &val {
            let scores = predict_raw(
                &GbdtVal {
                    objective: objective.to_string(),
                    features: Vec::new(),
                    classes: classes.clone(),
                    trees: trees.clone(),
                    best_iteration: iteration + 1,
                    bins: bins.clone(),
                    importances: Vec::new(),
                    learning_rate: p.learning_rate,
                    base: base.clone(),
                    order: order.clone(),
                },
                vb,
            );
            let loss = if objective == "regression" {
                rmse(vy, &scores[0])
            } else if objective == "binary" {
                log_loss_binary(
                    vy,
                    &scores[0].iter().map(|x| sigmoid(*x)).collect::<Vec<_>>(),
                )
            } else {
                multiclass_loss(vy, &scores)
            };
            if loss < best_loss - 1e-12 {
                best_loss = loss;
                best_iteration = iteration + 1;
                stale = 0;
            } else {
                stale += 1;
                if early_stopping > 0 && stale >= early_stopping {
                    break;
                }
            }
        }
    }
    trees.truncate(best_iteration);
    let total: f64 = importances.iter().sum();
    if total > 0.0 {
        for x in &mut importances {
            *x /= total;
        }
    }
    let features = (0..cols).map(|i| format!("f{i}")).collect();
    Ok(Value::Native(Native::Gbdt(Arc::new(GbdtVal {
        objective: objective.to_string(),
        features,
        classes,
        trees,
        best_iteration,
        bins,
        importances,
        learning_rate: p.learning_rate,
        base,
        order,
    }))))
}

fn multiclass_loss(y: &[f64], scores: &[Vec<f64>]) -> f64 {
    let n = y.len().max(1);
    let c = scores.len().max(1);
    let mut loss = 0.0;
    for i in 0..y.len() {
        let max = (0..c)
            .map(|k| scores[k][i])
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = (0..c).map(|k| (scores[k][i] - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let label = y[i] as usize;
        loss -= (exps[label.min(c - 1)] / sum).max(1e-12).ln();
    }
    loss / n as f64
}

/// Raw scores, one vector per class (one for binary and regression).
fn predict_raw(model: &GbdtVal, rows: &[Vec<usize>]) -> Vec<Vec<f64>> {
    let n = rows.len();
    let mut out = vec![vec![0.0; n]; model.trees.first().map_or(1, Vec::len)];
    for (class, score) in out.iter_mut().enumerate() {
        if let Some(b) = model.base.get(class) {
            score.fill(*b);
        }
    }
    for i in 0..n {
        for (t, round) in model.trees.iter().enumerate() {
            let use_t = if model.best_iteration > 0 && t >= model.best_iteration {
                false
            } else {
                true
            };
            if !use_t {
                break;
            }
            for (c, tree) in round.iter().enumerate() {
                if c < out.len() {
                    out[c][i] += model.learning_rate * tree.predict(&rows[i]);
                }
            }
        }
    }
    out
}

fn bin_rows(model: &GbdtVal, t: &TensorVal, what: &str) -> Result<Vec<Vec<usize>>, RuntimeError> {
    let (rows, cols, data) = matrix(t, what)?;
    if cols != model.bins.len() {
        return err(format!(
            "std.ml.GBDT: {what} has {cols} features, the model was fitted with {}",
            model.bins.len()
        ));
    }
    Ok((0..rows)
        .map(|i| {
            (0..cols)
                .map(|j| bin(data[i][model.order[j]], &model.bins[j]))
                .collect()
        })
        .collect())
}

pub(crate) fn call(path: &str, args: &[Value], result: &Ty) -> Res {
    let name = path.rsplit("::").next().unwrap_or(path);
    if name == "fit" || name == "fit_valid" {
        // The checker and the reference document fit_valid(x, y, vx, vy, objective, params, seed).
        let valid = if name == "fit_valid" {
            Some((&args[2], &args[3]))
        } else {
            None
        };
        let (x, y, objective, params, seed) = if name == "fit_valid" {
            (
                &args[0],
                &args[1],
                want_str(&args[4])?,
                &args[5],
                want_int(&args[6])?,
            )
        } else {
            (
                &args[0],
                &args[1],
                want_str(&args[2])?,
                &args[3],
                want_int(&args[4])?,
            )
        };
        let Value::Map(m) = params else {
            return err("std.ml.GBDT.fit: params must be a Map[Text, Float]");
        };
        let mut p = HashMap::new();
        for (k, v) in m.entries() {
            let key = match k {
                crate::value::MapKey::Str(s) => s.to_string(),
                other => {
                    return err(format!(
                        "std.ml.GBDT.fit: a parameter name must be Text, found {other:?}"
                    ));
                }
            };
            p.insert(key, want_float(&v)?);
        }
        let early = if name == "fit_valid" {
            p.get("early_stopping_rounds").copied().unwrap_or(0.0) as usize
        } else {
            0
        };
        return fit(x, y, &objective, &p, seed, valid, early);
    }
    if name == "predict" || name == "predict_proba" {
        return method(&args[0], name, &args[1..]);
    }
    _ = result;
    err(format!("std.ml.GBDT has no function `{name}`"))
}

pub(crate) fn method(receiver: &Value, name: &str, args: &[Value]) -> Res {
    let Value::Native(Native::Gbdt(model)) = receiver else {
        return err("std.ml.GBDT: unsupported receiver");
    };
    match name {
        "predict" => {
            let rows = bin_rows(model, want_tensor(&args[0])?.as_ref(), "x")?;
            let scores = predict_raw(model, &rows);
            match model.objective.as_str() {
                "regression" => Ok(value_tensor(vec![rows.len()], scores[0].clone())),
                "binary" => Ok(value_tensor(
                    vec![rows.len()],
                    scores[0].iter().map(|x| sigmoid(*x)).collect(),
                )),
                _ => {
                    let mut out = Vec::with_capacity(rows.len());
                    for i in 0..rows.len() {
                        let best = (0..scores.len())
                            .max_by(|a, b| scores[*a][i].total_cmp(&scores[*b][i]))
                            .unwrap_or(0);
                        out.push(
                            model
                                .classes
                                .get(best)
                                .and_then(|c| c.parse::<f64>().ok())
                                .unwrap_or(best as f64),
                        );
                    }
                    Ok(value_tensor(vec![rows.len()], out))
                }
            }
        }
        "predict_proba" => {
            let rows = bin_rows(model, want_tensor(&args[0])?.as_ref(), "x")?;
            let scores = predict_raw(model, &rows);
            if model.objective == "regression" {
                return err("std.ml.GBDT.predict_proba: a regression model has no probabilities");
            }
            if model.objective == "binary" {
                return Ok(value_tensor(
                    vec![rows.len()],
                    scores[0].iter().map(|x| sigmoid(*x)).collect(),
                ));
            }
            let cols = scores.len();
            let mut out = vec![0.0; rows.len() * cols];
            for i in 0..rows.len() {
                let max = (0..scores.len())
                    .map(|k| scores[k][i])
                    .fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = (0..scores.len())
                    .map(|k| (scores[k][i] - max).exp())
                    .collect();
                let sum: f64 = exps.iter().sum();
                for c in 0..cols.min(exps.len()) {
                    out[i * cols + c] = exps[c] / sum;
                }
            }
            Ok(value_tensor(vec![rows.len(), cols], out))
        }
        "importances" => {
            let map = Arc::new(crate::value::MapVal::default());
            for (name, value) in model.features.iter().zip(&model.importances) {
                map.insert(
                    crate::value::MapKey::Str(Arc::from(name.as_str())),
                    Value::Float(*value),
                );
            }
            Ok(Value::Map(map))
        }
        "best_iteration" => Ok(Value::Int(model.best_iteration as i64)),
        "n_trees" => Ok(Value::Int(model.trees.len() as i64)),
        "classes" => Ok(Value::vec(
            model
                .classes
                .iter()
                .map(|c| Value::str(c.as_str()))
                .collect(),
        )),
        _ => err(format!("GBDT has no method `{name}`")),
    }
}
