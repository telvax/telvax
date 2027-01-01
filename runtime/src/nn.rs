//! `std.nn`: reverse-mode autodiff over `Tensor[f32, ..]`, layers, losses and optimizers.
//!
//! A tape records the operations of one training step. Each operation creates a fresh tensor and
//! a node that remembers its inputs, so `backward` walks the nodes in reverse order and
//! accumulates one gradient per parameter name. Parameters are registered with `var` and read
//! back with `param` after an optimizer step. The values themselves are ordinary tensors, so
//! `std.model.save` can write a trained model without a new file format.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use telvax_hir::{Dim, Prim, Ty};

use crate::RuntimeError;
use crate::value::{GeneratorVal, Native, TensorVal, Value};

type Res = Result<Value, RuntimeError>;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

#[derive(Debug, Clone, Copy)]
enum Unary {
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Sum,
    Mean,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Binary {
    Add,
    Sub,
    Mul,
    MatMul,
    Mse,
    Bce,
    CrossEntropy,
}

#[derive(Debug, Clone, Copy)]
enum Node {
    Leaf,
    Unary { a: usize, op: Unary },
    Binary { a: usize, b: usize, op: Binary },
    Scale { a: usize, factor: f64 },
}

/// The recorded graph of one training step.
#[derive(Debug, Default)]
struct Graph {
    nodes: Vec<Node>,
    /// The tensor of every node, kept alive so an `Arc` address is a stable identity.
    values: Vec<Arc<TensorVal>>,
    ids: HashMap<usize, usize>,
}

/// Named parameters, their current values and the gradients of the last backward pass.
#[derive(Debug, Default)]
struct Params {
    names: Vec<String>,
    nodes: HashMap<String, usize>,
    current: HashMap<String, Arc<TensorVal>>,
    grads: HashMap<String, Arc<TensorVal>>,
}

#[derive(Debug, Default)]
pub struct NnTape {
    graph: Mutex<Graph>,
    params: Mutex<Params>,
}

impl NnTape {
    fn node(&self, t: &Arc<TensorVal>) -> Option<usize> {
        self.graph
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ids
            .get(&(Arc::as_ptr(t) as usize))
            .copied()
    }

    fn push(&self, t: Arc<TensorVal>, node: Node) -> usize {
        let mut g = self.graph.lock().unwrap_or_else(|e| e.into_inner());
        let id = g.nodes.len();
        g.ids.insert(Arc::as_ptr(&t) as usize, id);
        g.nodes.push(node);
        g.values.push(t);
        id
    }

    /// The node of a tensor made by this tape, or a new leaf for an external input.
    fn input(&self, t: &Arc<TensorVal>) -> usize {
        self.node(t)
            .unwrap_or_else(|| self.push(t.clone(), Node::Leaf))
    }

    fn register(&self, name: &str, t: Arc<TensorVal>) {
        let id = self
            .node(&t)
            .unwrap_or_else(|| self.push(t.clone(), Node::Leaf));
        let mut p = self.params.lock().unwrap_or_else(|e| e.into_inner());
        if !p.names.iter().any(|n| n == name) {
            p.names.push(name.to_string());
        }
        p.nodes.insert(name.to_string(), id);
        p.current.insert(name.to_string(), t);
    }

    fn param(&self, name: &str) -> Option<Arc<TensorVal>> {
        self.params
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .current
            .get(name)
            .cloned()
    }
}

/// What one `step` changes, kept in the optimizer so a new tape does not reset momentum.
#[derive(Debug, Clone, Copy)]
enum OptKind {
    Sgd,
    Adam,
}

#[derive(Debug)]
#[allow(clippy::type_complexity)]
pub struct NnOptimizer {
    kind: OptKind,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    /// `(first moment, second moment, iteration)` per parameter.
    slots: Mutex<HashMap<String, (Vec<f64>, Vec<f64>, u64)>>,
}

#[derive(Debug)]
pub struct NnGrad {
    grads: HashMap<String, Arc<TensorVal>>,
}

fn want_tensor(v: &Value) -> Result<Arc<TensorVal>, RuntimeError> {
    match v {
        Value::Tensor(t) => Ok(t.clone()),
        other => err(format!(
            "std.nn: expected a Tensor, found {}",
            other.type_name()
        )),
    }
}

fn want_tape(v: &Value) -> Result<Arc<NnTape>, RuntimeError> {
    match v {
        Value::Native(Native::NnTape(t)) => Ok(t.clone()),
        other => err(format!(
            "std.nn: expected a Tape, found {}",
            other.type_name()
        )),
    }
}

fn want_opt(v: &Value) -> Result<Arc<NnOptimizer>, RuntimeError> {
    match v {
        Value::Native(Native::NnOptimizer(o)) => Ok(o.clone()),
        other => err(format!(
            "std.nn: expected an optimizer, found {}",
            other.type_name()
        )),
    }
}

fn want_grad(v: &Value) -> Result<Arc<NnGrad>, RuntimeError> {
    match v {
        Value::Native(Native::NnGrad(g)) => Ok(g.clone()),
        other => err(format!(
            "std.nn: expected Grads, found {}",
            other.type_name()
        )),
    }
}

fn want_str(v: &Value) -> Result<String, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => err(format!(
            "std.nn: expected Text, found {}",
            other.type_name()
        )),
    }
}

fn want_float(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Float(x) => Ok(*x),
        Value::Int(i) => Ok(*i as f64),
        other => err(format!(
            "std.nn: expected a number, found {}",
            other.type_name()
        )),
    }
}

fn f32s(t: &TensorVal) -> Result<Vec<f32>, RuntimeError> {
    t.f32_slice()
        .map(|s| s.to_vec())
        .ok_or_else(|| RuntimeError::new("std.nn: tensors must have f32 elements"))
}

fn f64s(t: &TensorVal) -> Vec<f64> {
    t.to_f32_vec().into_iter().map(f64::from).collect()
}

fn tensor(shape: Vec<usize>, data: Vec<f64>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(
        shape,
        data.into_iter().map(|x| x as f32).collect(),
    )))
}

/// Shape from the checker's result type, like `std.tensor.zeros`.
fn expected_shape(result: &Ty, what: &str) -> Result<Vec<usize>, RuntimeError> {
    let Ty::Tensor { elem, shape } = result else {
        return err(format!(
            "std.nn.{what}: cannot infer the tensor type; annotate it"
        ));
    };
    if **elem != Ty::Prim(Prim::F32) {
        return err(format!("std.nn.{what}: needs Tensor[f32, ..]"));
    }
    shape
        .iter()
        .map(|d| match d {
            Dim::Lit(n) => Ok(*n as usize),
            Dim::Named(n) => err(format!(
                "std.nn.{what}: the dimension `{n}` is not known at runtime"
            )),
        })
        .collect()
}

fn same_shape(a: &TensorVal, b: &TensorVal, what: &str) -> Result<(), RuntimeError> {
    if a.shape != b.shape {
        return err(format!(
            "std.nn.{what}: shapes differ: {:?} and {:?}",
            a.shape, b.shape
        ));
    }
    Ok(())
}

fn mat_shape(
    a: &TensorVal,
    b: &TensorVal,
    what: &str,
) -> Result<(usize, usize, usize, bool), RuntimeError> {
    match (a.shape.as_slice(), b.shape.as_slice()) {
        ([m, k1], [k2, n]) if k1 == k2 => Ok((*m, *k1, *n, false)),
        ([m, k1], [k2]) if k1 == k2 => Ok((*m, *k1, 1, true)),
        _ => err(format!(
            "std.nn.{what}: need shapes [M, K] x [K, N] or [M, K] x [K], found {:?} and {:?}",
            a.shape, b.shape
        )),
    }
}

fn matmul_data(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, vector: bool) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for x in 0..k {
                sum += a[i * k + x] * if vector { b[x] } else { b[x * n + j] };
            }
            out[i * n + j] = sum;
        }
    }
    out
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax_row(xs: &[f64]) -> Vec<f64> {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let es: Vec<f64> = xs.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = es.iter().sum();
    es.iter().map(|x| x / sum).collect()
}

// ---- forward operations --------------------------------------------------------------------------

fn unary(tape: &Arc<NnTape>, v: &Value, op: Unary) -> Res {
    let t = want_tensor(v)?;
    let x = f64s(&t);
    let (shape, data) = match op {
        Unary::Relu => (t.shape.clone(), x.iter().map(|v| v.max(0.0)).collect()),
        Unary::Sigmoid => (t.shape.clone(), x.iter().map(|v| sigmoid(*v)).collect()),
        Unary::Tanh => (t.shape.clone(), x.iter().map(|v| v.tanh()).collect()),
        Unary::Softmax => {
            let cols = t.shape.last().copied().unwrap_or(0).max(1);
            let mut out = Vec::with_capacity(x.len());
            for row in x.chunks(cols) {
                out.extend(softmax_row(row));
            }
            (t.shape.clone(), out)
        }
        Unary::Sum => (vec![1], vec![x.iter().sum()]),
        Unary::Mean => (vec![1], vec![x.iter().sum::<f64>() / x.len().max(1) as f64]),
    };
    let out = Arc::new(TensorVal::from_f32(
        shape,
        data.into_iter().map(|x| x as f32).collect(),
    ));
    tape.push(
        out.clone(),
        Node::Unary {
            a: tape.input(&t),
            op,
        },
    );
    Ok(Value::Tensor(out))
}

fn scale(tape: &Arc<NnTape>, v: &Value, factor: f64) -> Res {
    let t = want_tensor(v)?;
    let data: Vec<f64> = f64s(&t).iter().map(|x| x * factor).collect();
    let out = Arc::new(TensorVal::from_f32(
        t.shape.clone(),
        data.into_iter().map(|x| x as f32).collect(),
    ));
    tape.push(
        out.clone(),
        Node::Scale {
            a: tape.input(&t),
            factor,
        },
    );
    Ok(Value::Tensor(out))
}

fn binary(tape: &Arc<NnTape>, a: &Value, b: &Value, op: Binary) -> Res {
    let ta = want_tensor(a)?;
    let tb = want_tensor(b)?;
    let x = f64s(&ta);
    let y = f64s(&tb);
    let (shape, data) = match op {
        Binary::Add | Binary::Sub | Binary::Mul => {
            same_shape(&ta, &tb, "elementwise")?;
            let data: Vec<f64> = match op {
                Binary::Add => x.iter().zip(&y).map(|(a, b)| a + b).collect(),
                Binary::Sub => x.iter().zip(&y).map(|(a, b)| a - b).collect(),
                _ => x.iter().zip(&y).map(|(a, b)| a * b).collect(),
            };
            (ta.shape.clone(), data)
        }
        Binary::MatMul => {
            let (m, k, n, vector) = mat_shape(&ta, &tb, "matmul")?;
            (vec![m, n], matmul_data(&x, &y, m, k, n, vector))
        }
        Binary::Mse | Binary::Bce => {
            same_shape(&ta, &tb, "loss")?;
            let n = x.len().max(1) as f64;
            let data = if op == Binary::Mse {
                x.iter()
                    .zip(&y)
                    .map(|(a, b)| (a - b).powi(2) / n)
                    .sum::<f64>()
            } else {
                x.iter()
                    .zip(&y)
                    .map(|(a, b)| {
                        let p = a.clamp(1e-7, 1.0 - 1e-7);
                        -(b * p.ln() + (1.0 - b) * (1.0 - p).ln()) / n
                    })
                    .sum::<f64>()
            };
            (vec![1], vec![data])
        }
        Binary::CrossEntropy => {
            let (n, c) = match ta.shape.as_slice() {
                [n, c] => (*n, *c),
                _ => return err("std.nn.cross_entropy: logits need shape [N, C]"),
            };
            if tb.shape.as_slice() != [n] {
                return err(format!(
                    "std.nn.cross_entropy: labels need shape [{n}], found {:?}",
                    tb.shape
                ));
            }
            let mut loss = 0.0;
            for i in 0..n {
                let row = softmax_row(&x[i * c..(i + 1) * c]);
                let label = y[i] as usize;
                if label >= c {
                    return err(format!(
                        "std.nn.cross_entropy: class {label} is outside [0, {c})"
                    ));
                }
                loss -= row[label].max(1e-12).ln();
            }
            (vec![1], vec![loss / n.max(1) as f64])
        }
    };
    let out = Arc::new(TensorVal::from_f32(
        shape,
        data.into_iter().map(|x| x as f32).collect(),
    ));
    tape.push(
        out.clone(),
        Node::Binary {
            a: tape.input(&ta),
            b: tape.input(&tb),
            op,
        },
    );
    Ok(Value::Tensor(out))
}

// ---- reverse pass ---------------------------------------------------------------------------------

/// Sums a gradient back to a smaller, broadcast shape (row-major, trailing axes aligned).
fn unbroadcast(g: &[f64], target: &[usize], source: &[usize]) -> Vec<f64> {
    if target == source {
        return g.to_vec();
    }
    let rank = target.len().max(source.len());
    let mut out = vec![0.0; target.iter().product::<usize>().max(1)];
    let tdim = |i: usize| *target.get(i).unwrap_or(&1);
    let sdim = |i: usize| *source.get(i).unwrap_or(&1);
    let mut strides = vec![1usize; rank];
    for i in (0..rank).rev() {
        strides[i] = (i + 1..rank).map(&tdim).product::<usize>().max(1);
    }
    for (flat, value) in g.iter().enumerate() {
        let mut rest = flat;
        let mut index = 0;
        for i in (0..rank).rev() {
            let d = sdim(i);
            let coord = rest % d.max(1);
            rest /= d.max(1);
            if coord < tdim(i) {
                index += coord * strides[i];
            }
        }
        if let Some(slot) = out.get_mut(index) {
            *slot += *value;
        }
    }
    out
}

fn add_grad(g: &mut [Option<Vec<f64>>], id: usize, delta: &[f64]) {
    match &mut g[id] {
        Some(v) => {
            for (a, b) in v.iter_mut().zip(delta) {
                *a += *b;
            }
        }
        slot => *slot = Some(delta.to_vec()),
    }
}

pub(crate) fn backward(tape: &Arc<NnTape>, loss: &Value) -> Res {
    let lt = want_tensor(loss)?;
    let graph = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
    let Some(lid) = graph.ids.get(&(Arc::as_ptr(&lt) as usize)).copied() else {
        return err("std.nn.backward: the loss was not computed on this tape");
    };
    let n = graph.nodes.len();
    let mut g: Vec<Option<Vec<f64>>> = vec![None; n];
    g[lid] = Some(vec![1.0; graph.values[lid].len()]);
    for i in (0..n).rev() {
        let Some(gi) = g[i].clone() else { continue };
        let val = |id: usize| f64s(&graph.values[id]);
        match graph.nodes[i] {
            Node::Leaf => {}
            Node::Scale { a, factor } => {
                add_grad(
                    &mut g,
                    a,
                    &gi.iter().map(|x| x * factor).collect::<Vec<_>>(),
                );
            }
            Node::Unary { a, op } => {
                let x = val(a);
                let y = val(i);
                let raw: Vec<f64> = match op {
                    Unary::Relu => x.iter().map(|v| if *v > 0.0 { 1.0 } else { 0.0 }).collect(),
                    Unary::Sigmoid => y.iter().map(|v| v * (1.0 - v)).collect(),
                    Unary::Tanh => y.iter().map(|v| 1.0 - v * v).collect(),
                    Unary::Softmax => {
                        let cols = graph.values[a].shape.last().copied().unwrap_or(0).max(1);
                        let mut out = vec![0.0; y.len()];
                        for r in 0..y.len() / cols {
                            let dot: f64 =
                                (0..cols).map(|c| gi[r * cols + c] * y[r * cols + c]).sum();
                            for c in 0..cols {
                                out[r * cols + c] = (gi[r * cols + c] - dot) * y[r * cols + c];
                            }
                        }
                        out
                    }
                    Unary::Sum => vec![1.0; x.len()],
                    Unary::Mean => vec![1.0 / x.len().max(1) as f64; x.len()],
                };
                let d: Vec<f64> = raw.into_iter().zip(&gi).map(|(a, b)| a * b).collect();
                add_grad(&mut g, a, &d);
            }
            Node::Binary { a, b, op } => {
                let x = val(a);
                let y = val(b);
                let n_out = x.len().max(1) as f64;
                match op {
                    Binary::Add => {
                        let ga = unbroadcast(&gi, &graph.values[a].shape, &graph.values[i].shape);
                        let gb = unbroadcast(&gi, &graph.values[b].shape, &graph.values[i].shape);
                        add_grad(&mut g, a, &ga);
                        add_grad(&mut g, b, &gb);
                    }
                    Binary::Sub => {
                        add_grad(&mut g, a, &gi);
                        add_grad(&mut g, b, &gi.iter().map(|v| -v).collect::<Vec<_>>());
                    }
                    Binary::Mul => {
                        add_grad(
                            &mut g,
                            a,
                            &gi.iter().zip(&y).map(|(g, v)| g * v).collect::<Vec<_>>(),
                        );
                        add_grad(
                            &mut g,
                            b,
                            &gi.iter().zip(&x).map(|(g, v)| g * v).collect::<Vec<_>>(),
                        );
                    }
                    Binary::MatMul => {
                        let (m, k, n, vector) =
                            mat_shape(&graph.values[a], &graph.values[b], "matmul")?;
                        // dA = g @ Bᵀ; dX = Aᵀ @ g.
                        let da = if vector {
                            let mut out = vec![0.0; m * k];
                            for i in 0..m {
                                for j in 0..k {
                                    out[i * k + j] = gi[i] * y[j];
                                }
                            }
                            out
                        } else {
                            // Bᵀ has shape [n, k]: bt[j * k + x] = B[x * n + j].
                            let mut bt = vec![0.0; n * k];
                            for x in 0..k {
                                for j in 0..n {
                                    bt[j * k + x] = y[x * n + j];
                                }
                            }
                            matmul_data(&gi, &bt, m, n, k, false)
                        };
                        let db = if vector {
                            // B has shape [k]: dB[j] = sum_i A[i, j] * g[i].
                            let mut out = vec![0.0; k];
                            for j in 0..k {
                                out[j] = (0..m).map(|i| x[i * k + j] * gi[i]).sum();
                            }
                            out
                        } else {
                            let mut at = vec![0.0; k * m];
                            for j in 0..k {
                                for i in 0..m {
                                    at[j * m + i] = x[i * k + j];
                                }
                            }
                            matmul_data(&at, &gi, k, m, 1, false)
                        };
                        add_grad(&mut g, a, &da);
                        add_grad(&mut g, b, &db);
                    }
                    Binary::Mse => {
                        let seed = gi.first().copied().unwrap_or(1.0);
                        let d: Vec<f64> = x
                            .iter()
                            .zip(&y)
                            .map(|(a, b)| 2.0 * (a - b) / n_out * seed)
                            .collect();
                        add_grad(&mut g, a, &d);
                        add_grad(&mut g, b, &d.iter().map(|v| -v).collect::<Vec<_>>());
                    }
                    Binary::Bce => {
                        let seed = gi.first().copied().unwrap_or(1.0);
                        let d: Vec<f64> = x
                            .iter()
                            .zip(&y)
                            .map(|(a, b)| {
                                let p = a.clamp(1e-7, 1.0 - 1e-7);
                                (p - b) / (p * (1.0 - p)) / n_out * seed
                            })
                            .collect();
                        add_grad(&mut g, a, &d);
                        add_grad(&mut g, b, &d.iter().map(|v| -v).collect::<Vec<_>>());
                    }
                    Binary::CrossEntropy => {
                        let c = graph.values[a].shape.last().copied().unwrap_or(0);
                        let seed = gi.first().copied().unwrap_or(1.0);
                        let rows = y.len().max(1) as f64;
                        let mut d = vec![0.0; x.len()];
                        for (r, row) in x.chunks(c).enumerate() {
                            let probs = softmax_row(row);
                            let label = y[r] as usize;
                            for j in 0..c {
                                d[r * c + j] =
                                    (probs[j] - if j == label { 1.0 } else { 0.0 }) / rows * seed;
                            }
                        }
                        add_grad(&mut g, a, &d);
                    }
                }
            }
        }
    }
    let mut result = NnGrad {
        grads: HashMap::new(),
    };
    {
        let p = tape.params.lock().unwrap_or_else(|e| e.into_inner());
        for name in &p.names {
            if let Some(id) = p.nodes.get(name)
                && let Some(gradient) = g.get(*id).and_then(|v| v.as_ref())
            {
                let t = Arc::new(TensorVal::from_f32(
                    graph.values[*id].shape.clone(),
                    gradient.iter().map(|x| *x as f32).collect(),
                ));
                result.grads.insert(name.clone(), t);
            }
        }
    }
    drop(graph);
    let mut p = tape.params.lock().unwrap_or_else(|e| e.into_inner());
    for (name, t) in &result.grads {
        p.grads.insert(name.clone(), t.clone());
    }
    Ok(Value::Native(Native::NnGrad(Arc::new(result))))
}

pub(crate) fn step(opt: &Arc<NnOptimizer>, tape: &Arc<NnTape>) -> Res {
    let mut p = tape.params.lock().unwrap_or_else(|e| e.into_inner());
    let mut slots = opt.slots.lock().unwrap_or_else(|e| e.into_inner());
    let names = p.names.clone();
    for name in names {
        let Some(pv) = p.current.get(&name).cloned() else {
            continue;
        };
        let Some(gr) = p.grads.get(&name).cloned() else {
            continue;
        };
        let mut value = f64s(&pv);
        let g = f64s(&gr);
        if value.len() != g.len() {
            return err(format!(
                "std.nn.step: gradient of `{name}` has {} values, parameter has {}",
                g.len(),
                value.len()
            ));
        }
        match opt.kind {
            OptKind::Sgd => {
                for (v, g) in value.iter_mut().zip(&g) {
                    *v -= opt.lr * g;
                }
            }
            OptKind::Adam => {
                let entry = slots.entry(name.clone()).or_insert((
                    vec![0.0; value.len()],
                    vec![0.0; value.len()],
                    0,
                ));
                entry.2 += 1;
                let t = entry.2 as f64;
                let correction1 = 1.0 - opt.beta1.powf(t);
                let correction2 = 1.0 - opt.beta2.powf(t);
                for (i, v) in value.iter_mut().enumerate() {
                    entry.0[i] = opt.beta1 * entry.0[i] + (1.0 - opt.beta1) * g[i];
                    entry.1[i] = opt.beta2 * entry.1[i] + (1.0 - opt.beta2) * g[i] * g[i];
                    let m = entry.0[i] / correction1;
                    let v2 = entry.1[i] / correction2;
                    *v -= opt.lr * m / (v2.sqrt() + opt.eps);
                }
            }
        }
        let updated = Arc::new(TensorVal::from_f32(
            pv.shape.clone(),
            value.into_iter().map(|x| x as f32).collect(),
        ));
        p.current.insert(name, updated);
    }
    Ok(Value::Unit)
}

// ---- dispatch --------------------------------------------------------------------------------------

pub(crate) fn call(path: &str, args: &[Value], result: &Ty) -> Res {
    let name = path.rsplit("::").next().unwrap_or(path);
    match name {
        "new" if path.contains("Tape") => {
            Ok(Value::Native(Native::NnTape(Arc::new(NnTape::default()))))
        }
        "bind" => {
            let tape = want_tape(&args[0])?;
            let label = want_str(&args[1])?;
            let t = want_tensor(&args[2])?;
            f32s(&t)?;
            tape.register(&label, t.clone());
            Ok(Value::Tensor(t))
        }
        "init" => {
            let seed = want_float(&args[0])? as i64;
            let salt = want_float(&args[1])? as i64;
            let shape = expected_shape(result, "init")?;
            let g = GeneratorVal::new(seed.wrapping_mul(6_364_136_223_846_793_005) ^ salt);
            let fan_in = if shape.len() >= 2 {
                shape[1..].iter().product::<usize>()
            } else {
                1
            }
            .max(1) as f64;
            let scale = fan_in.sqrt().recip();
            let data: Vec<f64> = (0..shape.iter().product::<usize>())
                .map(|_| (g.float() * 2.0 - 1.0) * scale)
                .collect();
            Ok(tensor(shape, data))
        }
        "linear" => {
            let tape = want_tape(&args[0])?;
            let z = binary(&tape, &args[1], &args[2], Binary::MatMul)?;
            let b = want_tensor(&args[3])?;
            let zt = want_tensor(&z)?;
            let bias = f64s(&b);
            let data: Vec<f64> = if zt.shape == b.shape {
                f64s(&zt).iter().zip(&bias).map(|(a, b)| a + b).collect()
            } else if bias.len() == 1 {
                f64s(&zt).iter().map(|a| a + bias[0]).collect()
            } else if zt.shape.last() == b.shape.last() {
                let cols = zt.shape.last().copied().unwrap_or(1);
                f64s(&zt)
                    .iter()
                    .enumerate()
                    .map(|(i, a)| a + bias[i % cols])
                    .collect()
            } else {
                return err(format!(
                    "std.nn.linear: bias shape {:?} does not match the product {:?}",
                    b.shape, zt.shape
                ));
            };
            let out = Arc::new(TensorVal::from_f32(
                zt.shape.clone(),
                data.into_iter().map(|x| x as f32).collect(),
            ));
            tape.push(
                out.clone(),
                Node::Binary {
                    a: tape.input(&zt),
                    b: tape.input(&b),
                    op: Binary::Add,
                },
            );
            Ok(Value::Tensor(out))
        }
        "add" => binary(&want_tape(&args[0])?, &args[1], &args[2], Binary::Add),
        "sub" => binary(&want_tape(&args[0])?, &args[1], &args[2], Binary::Sub),
        "mul" => binary(&want_tape(&args[0])?, &args[1], &args[2], Binary::Mul),
        "matmul" => binary(&want_tape(&args[0])?, &args[1], &args[2], Binary::MatMul),
        "scale" => {
            let f = want_float(&args[2])?;
            scale(&want_tape(&args[0])?, &args[1], f)
        }
        "relu" => unary(&want_tape(&args[0])?, &args[1], Unary::Relu),
        "sigmoid" => unary(&want_tape(&args[0])?, &args[1], Unary::Sigmoid),
        "tanh" => unary(&want_tape(&args[0])?, &args[1], Unary::Tanh),
        "softmax" => unary(&want_tape(&args[0])?, &args[1], Unary::Softmax),
        "sum" => unary(&want_tape(&args[0])?, &args[1], Unary::Sum),
        "mean" => unary(&want_tape(&args[0])?, &args[1], Unary::Mean),
        "mse" => binary(&want_tape(&args[0])?, &args[1], &args[2], Binary::Mse),
        "bce" => binary(&want_tape(&args[0])?, &args[1], &args[2], Binary::Bce),
        "cross_entropy" => binary(
            &want_tape(&args[0])?,
            &args[1],
            &args[2],
            Binary::CrossEntropy,
        ),
        "backward" => backward(&want_tape(&args[0])?, &args[1]),
        "param" => {
            let tape = want_tape(&args[0])?;
            let label = want_str(&args[1])?;
            let shape = expected_shape(result, "param")?;
            let t = tape.param(&label).ok_or_else(|| {
                RuntimeError::new(format!(
                    "std.nn.param: `{label}` was not registered on the tape"
                ))
            })?;
            if t.shape != shape {
                return err(format!(
                    "std.nn.param: `{label}` has shape {:?}, but the context expects {shape:?}",
                    t.shape
                ));
            }
            Ok(Value::Tensor(t))
        }
        "grad" => {
            let g = want_grad(&args[0])?;
            let label = want_str(&args[1])?;
            let shape = expected_shape(result, "grad")?;
            let t = g.grads.get(&label).ok_or_else(|| {
                RuntimeError::new(format!("std.nn.grad: no gradient for `{label}`"))
            })?;
            if t.shape != shape {
                return err(format!(
                    "std.nn.grad: `{label}` has shape {:?}, but the context expects {shape:?}",
                    t.shape
                ));
            }
            Ok(Value::Tensor(t.clone()))
        }
        "step" => step(&want_opt(&args[0])?, &want_tape(&args[1])?),
        _ => err(format!("std.nn has no function `{name}`")),
    }
}

pub(crate) fn new_opt(path: &str, args: &[Value]) -> Res {
    let name = if path.contains("SGD") {
        "SGD"
    } else if path.contains("Adam") {
        "Adam"
    } else {
        path.rsplit("::").next().unwrap_or(path)
    };
    match name {
        "SGD" => Ok(Value::Native(Native::NnOptimizer(Arc::new(NnOptimizer {
            kind: OptKind::Sgd,
            lr: want_float(&args[0])?,
            beta1: 0.0,
            beta2: 0.0,
            eps: 0.0,
            slots: Mutex::new(HashMap::new()),
        })))),
        "Adam" => {
            let (lr, b1, b2, eps) = (
                want_float(&args[0])?,
                want_float(&args[1])?,
                want_float(&args[2])?,
                want_float(&args[3])?,
            );
            if !(0.0..1.0).contains(&b1) || !(0.0..1.0).contains(&b2) || eps <= 0.0 {
                return err(
                    "std.nn.Adam.new: beta1 and beta2 must be in [0, 1) and epsilon positive",
                );
            }
            Ok(Value::Native(Native::NnOptimizer(Arc::new(NnOptimizer {
                kind: OptKind::Adam,
                lr,
                beta1: b1,
                beta2: b2,
                eps,
                slots: Mutex::new(HashMap::new()),
            }))))
        }
        _ => err(format!("std.nn has no optimizer `{name}`")),
    }
}

pub(crate) fn method(receiver: &Value, name: &str, args: &[Value]) -> Res {
    match receiver {
        Value::Native(Native::NnTape(t)) => match name {
            "bind" => {
                let label = want_str(&args[0])?;
                let value = want_tensor(&args[1])?;
                t.register(&label, value.clone());
                Ok(Value::Tensor(value))
            }
            "backward" => backward(t, &args[0]),
            "param" => {
                let label = want_str(&args[0])?;
                let t = t.param(&label).ok_or_else(|| {
                    RuntimeError::new(format!("std.nn.param: `{label}` is unknown"))
                })?;
                Ok(Value::Tensor(t))
            }
            _ => err(format!("Tape has no method `{name}`")),
        },
        Value::Native(Native::NnGrad(g)) => match name {
            "get" => {
                let label = want_str(&args[0])?;
                let t = g.grads.get(&label).ok_or_else(|| {
                    RuntimeError::new(format!("std.nn.grad: no gradient for `{label}`"))
                })?;
                Ok(Value::Tensor(t.clone()))
            }
            _ => err(format!("Grads has no method `{name}`")),
        },
        Value::Native(Native::NnOptimizer(o)) => match name {
            "step" => step(o, &want_tape(&args[0])?),
            _ => err(format!("Optimizer has no method `{name}`")),
        },
        _ => err("std.nn: unsupported receiver"),
    }
}
