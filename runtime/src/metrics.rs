//! Native evaluation metrics over compact `f64` score/probability buffers and `i64` labels
//! (RFC 0055 §2, #665).
//!
//! `auc` is rank-based with average ranks for ties, matching scikit-learn's `roc_auc_score`.
//! Scores are ordered with `-0.0 == 0.0` and NaN last (RFC 0047). Reductions follow the
//! deterministic pairwise-128 accumulation contract of RFC 0050.

use std::cmp::Ordering;

use crate::accum::{pairwise_sum, pairwise_sum_by};
use crate::interp::RuntimeError;
use crate::value::{Value, VecStorageRef};

const EPS: f64 = 1e-15;

fn err(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::new(msg)
}

/// Total order used by RFC 0047 / RFC 0055: `-0.0 == 0.0`, all NaNs equal and last.
pub(crate) fn cmp_score(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else {
                a.total_cmp(&b)
            }
        }
    }
}

fn check_inputs(scores: &[f64], labels: &[i64], score_name: &str) -> Result<(), RuntimeError> {
    if scores.len() != labels.len() {
        return Err(err(format!(
            "{score_name} has {} element(s) but labels has {}: lengths must match",
            scores.len(),
            labels.len()
        )));
    }
    if let Some(i) = labels.iter().position(|&y| y != 0 && y != 1) {
        return Err(err(format!(
            "labels[{}] is {}: binary labels must be 0 or 1",
            i, labels[i]
        )));
    }
    Ok(())
}

/// Sum of average ranks of the positive rows, minus `pos * (pos + 1) / 2` (the Mann-Whitney U
/// statistic). Rank 1 is the smallest score; ties share the average of their ranks.
pub(crate) fn rank_sum(scores: &[f64], labels: &[i64]) -> Result<f64, RuntimeError> {
    check_inputs(scores, labels, "scores")?;
    let n = scores.len();
    if n == 0 {
        return Ok(0.0);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| cmp_score(scores[i], scores[j]).then_with(|| i.cmp(&j)));
    let mut ranks = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && cmp_score(scores[order[j]], scores[order[i]]) == Ordering::Equal {
            j += 1;
        }
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for k in i..j {
            if labels[order[k]] == 1 {
                ranks.push(avg_rank);
            }
        }
        i = j;
    }
    Ok(pairwise_sum(&ranks))
}

/// Rank-based ROC AUC with average tie ranks. Returns `0.5` when only one class is present.
pub(crate) fn auc(scores: &[f64], labels: &[i64]) -> Result<f64, RuntimeError> {
    check_inputs(scores, labels, "scores")?;
    let n = scores.len();
    let pos = labels.iter().filter(|&&y| y == 1).count() as i64;
    let neg = n as i64 - pos;
    if pos == 0 || neg == 0 {
        return Ok(0.5);
    }
    let rs = rank_sum(scores, labels)?;
    Ok((rs - (pos * (pos + 1)) as f64 / 2.0) / (pos * neg) as f64)
}

/// Confusion counts `(tp, fp, fn_)` of binary predictions `score >= threshold`.
pub(crate) fn f1_counts(scores: &[f64], labels: &[i64], threshold: f64) -> (i64, i64, i64) {
    let mut tp = 0i64;
    let mut fp = 0i64;
    let mut fn_ = 0i64;
    for (&s, &y) in scores.iter().zip(labels) {
        let pred = s >= threshold;
        match (pred, y == 1) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => {}
        }
    }
    (tp, fp, fn_)
}

/// F1 of binary predictions `score >= threshold`, with `2 * tp / (2 * tp + fp + fn)`.
pub(crate) fn f1(scores: &[f64], labels: &[i64], threshold: f64) -> Result<f64, RuntimeError> {
    check_inputs(scores, labels, "scores")?;
    let (tp, fp, fn_) = f1_counts(scores, labels, threshold);
    let denom = 2 * tp + fp + fn_;
    if denom == 0 {
        Ok(0.0)
    } else {
        Ok((2 * tp) as f64 / denom as f64)
    }
}

/// Pairwise-128 sum of `-ln(clipped probability)` terms (used by the compiled log-loss loop).
pub(crate) fn log_loss_terms(probs: &[f64], labels: &[i64], eps: f64, upper: f64) -> f64 {
    pairwise_sum_by(probs.len(), |i| {
        let p = probs[i].max(eps).min(upper);
        if labels[i] == 1 {
            -p.ln()
        } else {
            -(1.0 - p).ln()
        }
    })
}

/// Binary log loss of probabilities, with the `[1e-15, 1 - 1e-15]` clip and pairwise-128 reduction.
pub(crate) fn log_loss(probs: &[f64], labels: &[i64]) -> Result<f64, RuntimeError> {
    check_inputs(probs, labels, "probabilities")?;
    let n = probs.len();
    if n == 0 {
        return Ok(0.0);
    }
    Ok(log_loss_terms(probs, labels, EPS, 1.0 - EPS) / n as f64)
}

/// Reads a numeric column from a compact `VecVal` or rank-1 tensor as `f64`.
fn read_scores(v: &Value, what: &str) -> Result<Vec<f64>, RuntimeError> {
    match v {
        Value::Vec(vec) => vec.with_storage(|s| match s {
            VecStorageRef::F64(xs) => Ok(xs.to_vec()),
            VecStorageRef::I64(xs) => Ok(xs.iter().map(|&i| i as f64).collect()),
            VecStorageRef::I64Range { start, end } => {
                Ok((start..end.max(start)).map(|i| i as f64).collect())
            }
            VecStorageRef::Boxed(xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for (i, x) in xs.iter().enumerate() {
                    match x {
                        Value::Float(f) => out.push(*f),
                        Value::Int(n) => out.push(*n as f64),
                        other => {
                            return Err(err(format!(
                                "{what}[{i}] must be a number, found {}",
                                other.type_name()
                            )));
                        }
                    }
                }
                Ok(out)
            }
            _ => Err(err(format!(
                "{what} must be a numeric list or rank-1 tensor"
            ))),
        }),
        Value::Tensor(t) => {
            if t.shape.len() != 1 {
                return Err(err(format!(
                    "{what} must have 1 dimension, found {}",
                    t.shape.len()
                )));
            }
            Ok(t.to_f64_vec())
        }
        other => Err(err(format!(
            "{what} must be a numeric list or rank-1 tensor, found {}",
            other.type_name()
        ))),
    }
}

/// Reads a binary `i64` label column from a compact `VecVal` or rank-1 tensor.
fn read_labels(v: &Value, what: &str) -> Result<Vec<i64>, RuntimeError> {
    match v {
        Value::Vec(vec) => vec.with_storage(|s| match s {
            VecStorageRef::I64(xs) => Ok(xs.to_vec()),
            VecStorageRef::I64Range { start, end } => Ok((start..end.max(start)).collect()),
            VecStorageRef::Boxed(xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for (i, x) in xs.iter().enumerate() {
                    match x {
                        Value::Int(n) => out.push(*n),
                        other => {
                            return Err(err(format!(
                                "{what}[{i}] must be an Int, found {}",
                                other.type_name()
                            )));
                        }
                    }
                }
                Ok(out)
            }
            _ => Err(err(format!("{what} must be an Int list or rank-1 tensor"))),
        }),
        Value::Tensor(t) => {
            if t.shape.len() != 1 {
                return Err(err(format!(
                    "{what} must have 1 dimension, found {}",
                    t.shape.len()
                )));
            }
            use arrow::array::{Int32Array, Int64Array};
            use arrow::datatypes::DataType;
            match t.dtype() {
                DataType::Int64 => Ok(t
                    .array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .map(|a| a.values().to_vec())
                    .unwrap_or_default()),
                DataType::Int32 => Ok(t
                    .array
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .map(|a| a.values().iter().map(|&v| i64::from(v)).collect())
                    .unwrap_or_default()),
                other => Err(err(format!("{what} must be an Int tensor, found {other}"))),
            }
        }
        other => Err(err(format!(
            "{what} must be an Int list or rank-1 tensor, found {}",
            other.type_name()
        ))),
    }
}

pub(crate) fn call(path: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    let name = path.rsplit("::").next().unwrap_or(path);
    match name {
        "auc" | "rank_sum" => {
            if args.len() != 2 {
                return Err(err(format!(
                    "{path}: expected 2 argument(s), found {}",
                    args.len()
                )));
            }
            let scores = read_scores(&args[0], "scores")?;
            let labels = read_labels(&args[1], "labels")?;
            let v = if name == "auc" {
                auc(&scores, &labels)?
            } else {
                rank_sum(&scores, &labels)?
            };
            Ok(Value::Float(v))
        }
        "f1" => {
            if !(2..=3).contains(&args.len()) {
                return Err(err(format!(
                    "{path}: expected 2 to 3 argument(s), found {}",
                    args.len()
                )));
            }
            let scores = read_scores(&args[0], "scores")?;
            let labels = read_labels(&args[1], "labels")?;
            let threshold = match args.get(2) {
                Some(Value::Float(x)) => *x,
                Some(Value::Int(i)) => *i as f64,
                Some(other) => {
                    return Err(err(format!(
                        "{path}: threshold must be a Float, found {}",
                        other.type_name()
                    )));
                }
                None => 0.5,
            };
            Ok(Value::Float(f1(&scores, &labels, threshold)?))
        }
        "log_loss" => {
            if args.len() != 2 {
                return Err(err(format!(
                    "{path}: expected 2 argument(s), found {}",
                    args.len()
                )));
            }
            let probs = read_scores(&args[0], "probabilities")?;
            let labels = read_labels(&args[1], "labels")?;
            Ok(Value::Float(log_loss(&probs, &labels)?))
        }
        other => Err(err(format!(
            "std function `std::metrics::{other}` is not implemented by the runtime"
        ))),
    }
}
