//! Native streaming L2-regularized logistic SGD kernel (RFC 0050, #634).
//!
//! Batches are contiguous, deterministic, sequential slices with no shuffle and no padding; the
//! final batch divides by its actual row count. Every reduction uses the deterministic pairwise
//! accumulation contract from `crate::accum`, so the 20-epoch trajectory is bit-reproducible and
//! agrees with the BLAS/NumPy reference within the benchmark tolerances. Kernel memory is one
//! `batch_size` f64 error vector plus `D` gradient/weight values, independent of the dataset size.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array};
use arrow::compute::cast;
use arrow::datatypes::DataType;

use crate::accum::{BLOCK, combine, pairwise_sum, pairwise_sum_by, stable_sigmoid};
use crate::value::{Native, TableVal, TensorVal, Value};
use crate::{Interp, RuntimeError};

#[derive(Debug)]
pub struct LogisticSGDModelVal {
    pub(crate) weights: Vec<f64>,
    pub(crate) bias: f64,
}

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn want_i64(v: &Value, what: &str) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i),
        other => err(format!(
            "std.ml.{what}: expected an Int, found {}",
            other.type_name()
        )),
    }
}

fn want_f64(v: &Value, what: &str) -> Result<f64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i as f64),
        Value::Float(x) => Ok(*x),
        other => err(format!(
            "std.ml.{what}: expected a Float, found {}",
            other.type_name()
        )),
    }
}

fn want_str(v: &Value, what: &str) -> Result<String, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => err(format!(
            "std.ml.{what}: expected a Text, found {}",
            other.type_name()
        )),
    }
}

fn want_model<'a>(v: &'a Value, what: &str) -> Result<&'a Arc<LogisticSGDModelVal>, RuntimeError> {
    match v {
        Value::Native(Native::LogisticSGDModel(m)) => Ok(m),
        other => err(format!(
            "std.ml.{what}: expected a LogisticSGDModel, found {}",
            other.type_name()
        )),
    }
}

fn want_x<'a>(v: &'a Value, what: &str) -> Result<(usize, usize, &'a [f64]), RuntimeError> {
    let Value::Tensor(t) = v else {
        return err(format!(
            "std.ml.{what}: x must be a Tensor[f64, N, D], found {}",
            v.type_name()
        ));
    };
    if *t.dtype() != DataType::Float64 {
        return err(format!(
            "std.ml.{what}: x must be a Tensor[f64, N, D], found {} elements",
            t.dtype()
        ));
    }
    let [n, d] = t.shape.as_slice() else {
        return err(format!(
            "std.ml.{what}: x must be a Tensor[f64, N, D], found shape {:?}",
            t.shape
        ));
    };
    if *d < 1 {
        return err(format!("std.ml.{what}: D is {d}; it must be at least 1"));
    }
    let Some(xs) = t.f64_slice() else {
        return err(format!("std.ml.{what}: x must have an f64 buffer"));
    };
    Ok((*n, *d, xs))
}

#[allow(clippy::too_many_arguments)]
fn check_args(
    what: &str,
    epochs: i64,
    learning_rate: f64,
    batch_size: i64,
    l2: f64,
) -> Result<(usize, f64, usize, f64), RuntimeError> {
    if epochs < 0 {
        return err(format!(
            "std.ml.{what}: epochs is {epochs}; it must be at least 0"
        ));
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return err(format!(
            "std.ml.{what}: learning_rate is {learning_rate}; it must be finite and above 0"
        ));
    }
    if batch_size < 1 {
        return err(format!(
            "std.ml.{what}: batch_size is {batch_size}; it must be at least 1"
        ));
    }
    if !l2.is_finite() || l2 < 0.0 {
        return err(format!(
            "std.ml.{what}: l2 is {l2}; it must be finite and at least 0"
        ));
    }
    Ok((epochs as usize, learning_rate, batch_size as usize, l2))
}

/// One shared update loop for tensors and Arrow column batches.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
fn fit_sgd(
    n: usize,
    d: usize,
    epochs: usize,
    learning_rate: f64,
    batch_size: usize,
    l2: f64,
    x_at: impl Fn(usize, usize) -> f64,
    y_at: impl Fn(usize) -> f64,
    what: &str,
) -> Result<LogisticSGDModelVal, RuntimeError> {
    for i in 0..n {
        let y = y_at(i);
        if y != 0.0 && y != 1.0 {
            return err(format!(
                "std.ml.{what}: y[{i}] is {y}; labels must be 0.0 or 1.0"
            ));
        }
    }
    let mut w = vec![0.0; d];
    let mut b = 0.0;
    let mut e = vec![0.0; batch_size.min(n)];
    let mut grad = vec![0.0; d];
    for _ in 0..epochs {
        let mut start = 0;
        while start < n {
            let end = (start + batch_size).min(n);
            let m = end - start;
            for t in 0..m {
                let i = start + t;
                let z = pairwise_sum_by(d, |j| x_at(i, j) * w[j]) + b;
                e[t] = stable_sigmoid(z) - y_at(i);
            }
            for j in 0..d {
                let g = pairwise_sum_by(m, |t| x_at(start + t, j) * e[t]) / m as f64 + l2 * w[j];
                grad[j] = g;
            }
            let db = pairwise_sum(&e[..m]) / m as f64;
            for j in 0..d {
                w[j] -= learning_rate * grad[j];
            }
            b -= learning_rate * db;
            start = end;
        }
    }
    Ok(LogisticSGDModelVal {
        weights: w,
        bias: b,
    })
}

/// Dense row-major specialization of the same update loop, avoiding per-element closures.
#[allow(clippy::needless_range_loop)]
#[allow(clippy::too_many_arguments)]
fn fit_sgd_dense(
    n: usize,
    d: usize,
    epochs: usize,
    learning_rate: f64,
    batch_size: usize,
    l2: f64,
    x: &[f64],
    y: &[f64],
    what: &str,
) -> Result<LogisticSGDModelVal, RuntimeError> {
    for i in 0..n {
        let yi = y[i];
        if yi != 0.0 && yi != 1.0 {
            return err(format!(
                "std.ml.{what}: y[{i}] is {yi}; labels must be 0.0 or 1.0"
            ));
        }
    }
    let mut w = vec![0.0; d];
    let mut b = 0.0;
    let mut e = vec![0.0; batch_size.min(n)];
    let mut grad = vec![0.0; d];
    let mut blocks = vec![[0.0f64; BLOCK]; d];
    let mut totals: Vec<Vec<f64>> = vec![Vec::new(); d];
    for _ in 0..epochs {
        let mut start = 0;
        while start < n {
            let end = (start + batch_size).min(n);
            let m = end - start;
            for t in 0..m {
                let i = start + t;
                let row = &x[i * d..i * d + d];
                let z = pairwise_sum_by(d, |j| row[j] * w[j]) + b;
                e[t] = stable_sigmoid(z) - y[i];
            }
            for col in &mut totals {
                col.clear();
            }
            let mut pos = 0;
            for t in 0..m {
                let row = &x[(start + t) * d..(start + t + 1) * d];
                let et = e[t];
                for j in 0..d {
                    blocks[j][pos] = row[j] * et;
                }
                pos += 1;
                if pos == BLOCK {
                    for j in 0..d {
                        let mut s = 0.0;
                        for v in &blocks[j] {
                            s += v;
                        }
                        totals[j].push(s);
                    }
                    pos = 0;
                }
            }
            if pos > 0 {
                for j in 0..d {
                    let mut s = 0.0;
                    for v in &blocks[j][..pos] {
                        s += v;
                    }
                    totals[j].push(s);
                }
            }
            for j in 0..d {
                let block_sums = std::mem::take(&mut totals[j]);
                let g = combine(block_sums) / m as f64 + l2 * w[j];
                grad[j] = g;
            }
            let db = pairwise_sum(&e[..m]) / m as f64;
            for j in 0..d {
                w[j] -= learning_rate * grad[j];
            }
            b -= learning_rate * db;
            start = end;
        }
    }
    Ok(LogisticSGDModelVal {
        weights: w,
        bias: b,
    })
}

fn fit_logistic_sgd(args: &[Value]) -> Result<Value, RuntimeError> {
    const WHAT: &str = "fit_logistic_sgd";
    if args.len() != 6 {
        return err(format!(
            "std.ml.{WHAT}: expected 6 arguments (x, y, epochs, learning_rate, batch_size, l2), found {}",
            args.len()
        ));
    }
    let (n, d, x) = want_x(&args[0], WHAT)?;
    let Value::Tensor(y) = &args[1] else {
        return err(format!(
            "std.ml.{WHAT}: y must be a Tensor[f64, N], found {}",
            args[1].type_name()
        ));
    };
    if *y.dtype() != DataType::Float64 || y.shape.as_slice() != [n] {
        return err(format!(
            "std.ml.{WHAT}: y must be a Tensor[f64, {n}], found {:?} of {}",
            y.shape,
            y.dtype()
        ));
    }
    let y = y.to_f64_vec();
    let epochs = want_i64(&args[2], WHAT)?;
    let learning_rate = want_f64(&args[3], WHAT)?;
    let batch_size = want_i64(&args[4], WHAT)?;
    let l2 = want_f64(&args[5], WHAT)?;
    let (epochs, learning_rate, batch_size, l2) =
        check_args(WHAT, epochs, learning_rate, batch_size, l2)?;
    let model = fit_sgd_dense(n, d, epochs, learning_rate, batch_size, l2, x, &y, WHAT)?;
    Ok(Value::Native(Native::LogisticSGDModel(Arc::new(model))))
}

fn fit_logistic_sgd_batches(interp: &Interp, args: &[Value]) -> Result<Value, RuntimeError> {
    const WHAT: &str = "fit_logistic_sgd_batches";
    if args.len() != 6 {
        return err(format!(
            "std.ml.{WHAT}: expected 6 arguments (batches, y_column, epochs, learning_rate, batch_size, l2), found {}",
            args.len()
        ));
    }
    let table: Arc<TableVal> = match &args[0] {
        Value::Table(t) => t.clone(),
        Value::LazyTable(l) => crate::table::force_table(interp, l)?,
        other => {
            return err(format!(
                "std.ml.{WHAT}: batches must be a Table, found {}",
                other.type_name()
            ));
        }
    };
    let y_column = want_str(&args[1], WHAT)?;
    let epochs = want_i64(&args[2], WHAT)?;
    let learning_rate = want_f64(&args[3], WHAT)?;
    let batch_size = want_i64(&args[4], WHAT)?;
    let l2 = want_f64(&args[5], WHAT)?;
    let (epochs, learning_rate, batch_size, l2) =
        check_args(WHAT, epochs, learning_rate, batch_size, l2)?;

    let schema = table.batch()?.schema();
    let y_idx = schema.index_of(&y_column).map_err(|_| {
        RuntimeError::new(format!(
            "std.ml.{WHAT}: y_column `{y_column}` is not in the table"
        ))
    })?;
    let n = table.batch()?.num_rows();
    let mut columns: Vec<ArrayRef> = Vec::new();
    for (i, field) in schema.fields().iter().enumerate() {
        if i == y_idx {
            continue;
        }
        if !matches!(field.data_type(), DataType::Float32 | DataType::Float64) {
            return err(format!(
                "std.ml.{WHAT}: feature column `{}` is {}; expected Float",
                field.name(),
                field.data_type()
            ));
        }
        columns.push(
            cast(table.batch()?.column(i), &DataType::Float64).map_err(|e| {
                RuntimeError::new(format!("std.ml.{WHAT}: casting `{}`: {e}", field.name()))
            })?,
        );
    }
    let d = columns.len();
    if d < 1 {
        return err(format!("std.ml.{WHAT}: D is 0; it must be at least 1"));
    }
    let x: Vec<&[f64]> = columns
        .iter()
        .map(|c| {
            c.as_any()
                .downcast_ref::<Float64Array>()
                .expect("cast to f64")
                .values()
                .as_ref()
        })
        .collect();
    let y_col = cast(table.batch()?.column(y_idx), &DataType::Float64)
        .map_err(|e| RuntimeError::new(format!("std.ml.{WHAT}: casting `y_column`: {e}")))?;
    let y = y_col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("cast to f64")
        .values()
        .as_ref();
    let model = fit_sgd(
        n,
        d,
        epochs,
        learning_rate,
        batch_size,
        l2,
        |i, j| x[j][i],
        |i| y[i],
        WHAT,
    )?;
    Ok(Value::Native(Native::LogisticSGDModel(Arc::new(model))))
}

fn predict_logistic_sgd(args: &[Value]) -> Result<Value, RuntimeError> {
    const WHAT: &str = "predict_logistic_sgd";
    if args.len() != 2 {
        return err(format!(
            "std.ml.{WHAT}: expected 2 arguments (model, x), found {}",
            args.len()
        ));
    }
    let model = want_model(&args[0], WHAT)?;
    let (n, d, x) = want_x(&args[1], WHAT)?;
    if d != model.weights.len() {
        return err(format!(
            "std.ml.{WHAT}: x has {d} features, the model has {} weights",
            model.weights.len()
        ));
    }
    let w = &model.weights;
    let bias = model.bias;
    let mut out = vec![0.0; n];
    if d <= BLOCK {
        // Same ascending left-to-right f64 accumulation as `pairwise_sum_by` for a single block,
        // with the bias addition and sigmoid fused into the row loop (no per-row closure/call).
        for (dst, row) in out.iter_mut().zip(x.chunks_exact(d).take(n)) {
            let mut total = 0.0;
            for j in 0..d {
                total += row[j] * w[j];
            }
            *dst = stable_sigmoid(total + bias);
        }
    } else {
        for (i, dst) in out.iter_mut().enumerate() {
            let base = i * d;
            let z = pairwise_sum_by(d, |j| x[base + j] * w[j]) + bias;
            *dst = stable_sigmoid(z);
        }
    }
    Ok(Value::Tensor(Arc::new(TensorVal::from_f64(vec![n], out))))
}

pub(crate) fn call(interp: &Interp, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    match name {
        "fit_logistic_sgd" => fit_logistic_sgd(args),
        "fit_logistic_sgd_batches" => fit_logistic_sgd_batches(interp, args),
        "predict_logistic_sgd" => predict_logistic_sgd(args),
        other => err(format!("std.ml.{other} is not implemented")),
    }
}

pub(crate) fn method(receiver: &Value, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    let model = want_model(receiver, name)?;
    match name {
        "weights" => {
            if !args.is_empty() {
                return err("std.ml.LogisticSGDModel.weights: expected 0 arguments".to_string());
            }
            Ok(Value::vec(
                model.weights.iter().copied().map(Value::Float).collect(),
            ))
        }
        "bias" => {
            if !args.is_empty() {
                return err("std.ml.LogisticSGDModel.bias: expected 0 arguments".to_string());
            }
            Ok(Value::Float(model.bias))
        }
        other => err(format!("std.ml.LogisticSGDModel has no method `{other}`")),
    }
}
