//! `std.autograd`: generalized reverse-mode autodiff over `std.tensor` (RFC 0051, #623).
//!
//! A [`Tape`] is a dynamic, multi-call recording. Every differentiable `std.tensor` operation
//! invoked while a tape is active appends a node holding its inputs, output and the parameters
//! needed by its adjoint. [`VarCell`] is created by `std.autograd.watch` outside any forward pass;
//! gradients and optimizer slots are keyed by variable id and named by `VarCell.name`.
//!
//! `backward` walks the ancestor subgraph of `loss` in reverse order, applies each adjoint in
//! `grad_d` (`f32` for `f16`/`bf16`/`f32`, `f64` for `f64`) with RFC 0050 pairwise-128 reductions,
//! and by default consumes the tape. `checkpoint` records only captured inputs and the segment
//! closure, recomputing the forward segment on a temporary local tape during `backward`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use telvax_hir::Ty;

use crate::accum::{pairwise_dot_strided, pairwise_sum};
use crate::interp::{Interp, RuntimeError};
use crate::tensor::{
    DType, batch_broadcast_shape, batch_strides, broadcast_strides, cast_f64_to, coords, erf_f64,
    flat_at, flat_index, gather_mask, normalize_axis, strides, tensor_desc,
};
use crate::value::{Native, TensorVal, Value};

type Res<T = Value> = Result<T, RuntimeError>;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn grad_dtype(d: DType) -> DType {
    if d == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

fn want_tensor(v: &Value) -> Result<Arc<TensorVal>, RuntimeError> {
    match v {
        Value::Tensor(t) => Ok(t.clone()),
        #[cfg(feature = "cuda")]
        Value::Native(Native::DeviceTensor(_)) => err(
            "std.autograd: expected a host Tensor, found a device tensor; call std.tensor.to_host first",
        ),
        other => err(format!(
            "std.autograd: expected a Tensor, found {}",
            other.type_name()
        )),
    }
}

fn want_str(v: &Value) -> Result<String, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => err(format!(
            "std.autograd: expected Text, found {}",
            other.type_name()
        )),
    }
}

fn want_float(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Float(x) => Ok(*x),
        Value::Int(i) => Ok(*i as f64),
        other => err(format!(
            "std.autograd: expected a number, found {}",
            other.type_name()
        )),
    }
}

fn want_bool(v: &Value) -> Result<bool, RuntimeError> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => err(format!(
            "std.autograd: expected Bool, found {}",
            other.type_name()
        )),
    }
}

fn want_int(v: &Value) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i),
        other => err(format!(
            "std.autograd: expected Int, found {}",
            other.type_name()
        )),
    }
}

fn want_tape(v: &Value) -> Result<Arc<Tape>, RuntimeError> {
    match v {
        Value::Native(Native::AutoTape(t)) => Ok(t.clone()),
        other => err(format!(
            "std.autograd: expected a Tape, found {}",
            other.type_name()
        )),
    }
}

fn want_var(v: &Value) -> Result<Arc<VarCell>, RuntimeError> {
    match v {
        Value::Native(Native::AutoVar(v)) => Ok(v.clone()),
        other => err(format!(
            "std.autograd: expected a Var, found {}",
            other.type_name()
        )),
    }
}

fn want_grads(v: &Value) -> Result<Arc<Grads>, RuntimeError> {
    match v {
        Value::Native(Native::AutoGrad(g)) => Ok(g.clone()),
        other => err(format!(
            "std.autograd: expected Grads, found {}",
            other.type_name()
        )),
    }
}

fn f64s(t: &TensorVal) -> Vec<f64> {
    t.to_f64_vec()
}

pub(crate) fn f64s_of(t: &TensorVal) -> Vec<f64> {
    t.to_f64_vec()
}

fn grad_tensor(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Arc<TensorVal> {
    let n: usize = shape.iter().product();
    let mut v = data;
    v.resize(n, 0.0);
    match cast_f64_to(shape, v, dtype)
        .unwrap_or_else(|_| unreachable!("grad dtype is always valid"))
    {
        Value::Tensor(t) => t,
        _ => unreachable!("cast_f64_to always returns a tensor"),
    }
}

// ---- variables and interpreter state --------------------------------------------------------------

/// A watched parameter. Its value is an ordinary tensor, so it can be saved with `std.model.save`.
#[derive(Debug)]
pub struct VarCell {
    pub(crate) id: usize,
    pub(crate) name: String,
    pub(crate) trainable: AtomicBool,
    pub(crate) no_decay: bool,
    pub(crate) dtype: DType,
    value: Mutex<Arc<TensorVal>>,
    pub(crate) grad: Mutex<Option<Arc<TensorVal>>>,
}

impl VarCell {
    pub(crate) fn value(&self) -> Arc<TensorVal> {
        self.value.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn set_value(&self, t: Arc<TensorVal>, registry: &mut VarRegistry) {
        let mut slot = self.value.lock().unwrap_or_else(|e| e.into_inner());
        registry.track_ptr(t.clone(), self.id);
        *slot = t;
    }

    pub(crate) fn set_grad(&self, g: Option<Arc<TensorVal>>) {
        *self.grad.lock().unwrap_or_else(|e| e.into_inner()) = g;
    }
}

/// All variables watched in one interpreter, in watch order.
#[derive(Debug, Default)]
pub struct VarRegistry {
    pub(crate) vars: Vec<Arc<VarCell>>,
    /// Keeps each tensor alive so its `Arc` address cannot be reused by another tensor.
    by_ptr: HashMap<usize, (Arc<TensorVal>, usize)>,
}

impl VarRegistry {
    fn track_ptr(&mut self, t: Arc<TensorVal>, id: usize) {
        self.by_ptr.insert(Arc::as_ptr(&t) as usize, (t, id));
    }

    fn var_of(&self, t: &Arc<TensorVal>) -> Option<usize> {
        self.by_ptr
            .get(&(Arc::as_ptr(t) as usize))
            .map(|(_, id)| *id)
    }

    fn watch(
        &mut self,
        name: &str,
        t: Arc<TensorVal>,
        trainable: bool,
        no_decay: bool,
    ) -> Result<Arc<VarCell>, RuntimeError> {
        if self.vars.iter().any(|v| v.name == name) {
            return err(format!(
                "std.autograd.watch: parameter `{name}` is already watched"
            ));
        }
        let dtype = DType::from_tensor(&t)
            .map_err(|e| RuntimeError::new(format!("std.autograd.watch: {e}")))?;
        if !dtype.is_float() {
            return err(format!(
                "std.autograd.watch: parameter `{name}` must be a floating tensor, found {}",
                tensor_desc(&t)
            ));
        }
        let id = self.vars.len();
        let var = Arc::new(VarCell {
            id,
            name: name.to_string(),
            trainable: AtomicBool::new(trainable),
            no_decay,
            dtype,
            value: Mutex::new(t.clone()),
            grad: Mutex::new(None),
        });
        self.vars.push(var.clone());
        self.track_ptr(t, id);
        Ok(var)
    }
}

/// Per-interpreter autodiff state: watched variables and the dynamic recording scope.
#[derive(Debug)]
pub(crate) struct AutogradState {
    pub(crate) vars: Arc<Mutex<VarRegistry>>,
    active: Mutex<Vec<Scope>>,
    /// Maps the bits of a scalar result (`dot`, all-axis `sum`) to its graph node.
    scalars: Mutex<HashMap<u64, usize>>,
    /// Device-resident tape state for CUDA `DeviceTensor` values (RFC 0049, #622).
    #[cfg(feature = "cuda")]
    pub(crate) cuda: Arc<crate::cuda::autograd::DeviceAutogradState>,
}

#[derive(Clone, Debug)]
enum Scope {
    Tape(Arc<Tape>),
    NoGrad,
    /// A temporary tape running a `checkpoint` segment (forward or recompute).
    Local(Arc<Tape>),
}

impl AutogradState {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            vars: Arc::new(Mutex::new(VarRegistry::default())),
            active: Mutex::new(Vec::new()),
            scalars: Mutex::new(HashMap::new()),
            #[cfg(feature = "cuda")]
            cuda: crate::cuda::autograd::DeviceAutogradState::new(),
        })
    }

    fn push(&self, scope: Scope) {
        #[cfg(feature = "cuda")]
        match &scope {
            Scope::Tape(t) | Scope::Local(t) => self.cuda.push_tape(t.cuda_tape.clone()),
            Scope::NoGrad => self.cuda.push_no_grad(),
        }
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(scope);
    }

    fn pop(&self) {
        self.active.lock().unwrap_or_else(|e| e.into_inner()).pop();
        #[cfg(feature = "cuda")]
        self.cuda.pop();
    }

    fn active(&self) -> Option<Scope> {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last()
            .cloned()
    }

    fn with_active<F, R>(&self, scope: Scope, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        self.push(scope);
        let out = f();
        self.pop();
        out
    }
}

// ---- graph ----------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnOp {
    Relu,
    Sigmoid,
    Tanh,
    Silu,
    Sin,
    Cos,
    Exp,
    Ln,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Cbrt,
    Sign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReduceOp {
    Sum,
    Mean,
    Max,
    Argmax,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormOp {
    Rms,
    Layer,
}

#[derive(Debug, Clone)]
pub(crate) enum Op {
    Leaf,
    Binary(BinOp),
    Scale(f64),
    Unary(UnOp),
    Gelu {
        approximate: bool,
    },
    Softmax {
        axis: usize,
        mask: Option<Arc<TensorVal>>,
    },
    Reduce {
        op: ReduceOp,
        axis: Option<usize>,
        keepdims: bool,
    },
    MaskedFill {
        mask: Arc<TensorVal>,
    },
    Norm {
        op: NormOp,
        eps: f64,
        axis: usize,
        weight: Option<Arc<TensorVal>>,
        bias: Option<Arc<TensorVal>>,
    },
    MatMul,
    Transpose {
        d0: usize,
        d1: usize,
    },
    Concat {
        axis: usize,
        shapes: Vec<Vec<usize>>,
    },
    Reshape,
    Cast,
    Dot,
    Mse,
    Bce,
    CrossEntropy {
        ignore_index: Option<i64>,
    },
    /// Only captured inputs and the segment closure are kept; intermediates are recomputed.
    Checkpoint {
        captures: Vec<(usize, Arc<TensorVal>)>,
        closure: Value,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) op: Op,
    pub(crate) inputs: Vec<usize>,
    /// Forward value of each input, kept alive so `Arc` addresses are stable identities.
    pub(crate) values: Vec<Arc<TensorVal>>,
    pub(crate) output: Arc<TensorVal>,
}

#[derive(Debug, Default)]
pub(crate) struct Graph {
    pub(crate) nodes: Vec<Node>,
    pub(crate) ids: HashMap<usize, usize>,
    /// Variable leaves: `Arc` address -> node id.
    var_ids: HashMap<usize, usize>,
    /// During checkpoint replay: `Arc` address -> index in the checkpoint's `captures`.
    pub(crate) capture_ptrs: HashMap<usize, usize>,
    /// During checkpoint replay: capture index -> local node id.
    pub(crate) capture_ids: Vec<Option<usize>>,
    pub(crate) consumed: bool,
}

impl Graph {
    fn node_of(&self, t: &Arc<TensorVal>) -> Option<usize> {
        self.ids.get(&(Arc::as_ptr(t) as usize)).copied()
    }

    fn var_node(&mut self, _var_id: usize, t: &Arc<TensorVal>) -> usize {
        let ptr = Arc::as_ptr(t) as usize;
        if let Some(id) = self.var_ids.get(&ptr) {
            return *id;
        }
        let id = self.push(Node {
            op: Op::Leaf,
            inputs: Vec::new(),
            values: Vec::new(),
            output: t.clone(),
        });
        self.var_ids.insert(ptr, id);
        id
    }

    fn leaf(&mut self, t: &Arc<TensorVal>, _dtype: DType) -> usize {
        self.push(Node {
            op: Op::Leaf,
            inputs: Vec::new(),
            values: Vec::new(),
            output: t.clone(),
        })
    }

    fn push(&mut self, node: Node) -> usize {
        let id = self.nodes.len();
        self.ids.insert(Arc::as_ptr(&node.output) as usize, id);
        self.nodes.push(node);
        id
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.ids.clear();
        self.var_ids.clear();
        self.capture_ptrs.clear();
        self.capture_ids.clear();
    }
}

#[derive(Debug, Default)]
struct Captures {
    entries: Vec<(usize, Arc<TensorVal>)>,
    ptr_to_idx: HashMap<usize, usize>,
}

/// A dynamic, multi-call reverse-mode tape.
#[derive(Debug)]
pub struct Tape {
    pub(crate) state: std::sync::Weak<AutogradState>,
    #[cfg(feature = "cuda")]
    pub(crate) cuda_tape: Arc<crate::cuda::autograd::DeviceTape>,
    pub(crate) graph: Mutex<Graph>,
    /// Persistent gradients keyed by variable id, replaced or accumulated by `backward`.
    pub(crate) grads: Mutex<HashMap<usize, Arc<TensorVal>>>,
    retained: AtomicBool,
    /// Set for a checkpoint's forward local tape: captures come from this outer tape.
    outer: Option<Arc<Tape>>,
    captures: Mutex<Captures>,
}

impl Tape {
    pub(crate) fn state(&self) -> Arc<AutogradState> {
        self.state
            .upgrade()
            .expect("autograd state is alive while a tape exists")
    }

    pub(crate) fn new_in(state: &Arc<AutogradState>) -> Arc<Self> {
        Arc::new(Self {
            #[cfg(feature = "cuda")]
            cuda_tape: crate::cuda::autograd::DeviceTape::new_in(state),
            state: Arc::downgrade(state),
            graph: Mutex::new(Graph::default()),
            grads: Mutex::new(HashMap::new()),
            retained: AtomicBool::new(false),
            outer: None,
            captures: Mutex::new(Captures::default()),
        })
    }

    fn checkpoint_forward(state: &Arc<AutogradState>, outer: Arc<Tape>) -> Arc<Self> {
        Arc::new(Self {
            #[cfg(feature = "cuda")]
            cuda_tape: crate::cuda::autograd::DeviceTape::new_in(state),
            state: Arc::downgrade(state),
            graph: Mutex::new(Graph::default()),
            grads: Mutex::new(HashMap::new()),
            retained: AtomicBool::new(true),
            outer: Some(outer),
            captures: Mutex::new(Captures::default()),
        })
    }

    fn checkpoint_replay(
        state: &Arc<AutogradState>,
        captures: &[(usize, Arc<TensorVal>)],
    ) -> Arc<Self> {
        let t = Self::new_in(state);
        {
            let mut g = t.graph.lock().unwrap_or_else(|e| e.into_inner());
            g.capture_ids = vec![None; captures.len()];
            for (i, (_, tensor)) in captures.iter().enumerate() {
                g.capture_ptrs.insert(Arc::as_ptr(tensor) as usize, i);
            }
        }
        t
    }

    /// Resolve a tensor to its node id, registering a leaf for a watched Var or checkpoint capture.
    fn input(&self, t: &Arc<TensorVal>, dtype: DType) -> Option<usize> {
        let ptr = Arc::as_ptr(t) as usize;
        if let Some(id) = self
            .graph
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .node_of(t)
        {
            return Some(id);
        }
        if let Some(outer) = &self.outer {
            let outer_id = {
                let og = outer.graph.lock().unwrap_or_else(|e| e.into_inner());
                og.node_of(t)
            }
            .or_else(|| {
                let st = self.state();
                let vars = st.vars.lock().unwrap_or_else(|e| e.into_inner());
                vars.var_of(t).map(|vid| {
                    outer
                        .graph
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .var_node(vid, t)
                })
            })?;
            let idx = {
                let mut cap = self.captures.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(&i) = cap.ptr_to_idx.get(&ptr) {
                    i
                } else {
                    cap.entries.push((outer_id, t.clone()));
                    let i = cap.entries.len() - 1;
                    cap.ptr_to_idx.insert(ptr, i);
                    i
                }
            };
            let mut g = self.graph.lock().unwrap_or_else(|e| e.into_inner());
            let id = g.leaf(t, dtype);
            if g.capture_ids.len() <= idx {
                g.capture_ids.resize(idx + 1, None);
            }
            g.capture_ids[idx] = Some(id);
            return Some(id);
        }
        let capture = self
            .graph
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capture_ptrs
            .get(&ptr)
            .copied();
        if let Some(idx) = capture {
            let mut g = self.graph.lock().unwrap_or_else(|e| e.into_inner());
            let id = g.leaf(t, dtype);
            if g.capture_ids.len() <= idx {
                g.capture_ids.resize(idx + 1, None);
            }
            g.capture_ids[idx] = Some(id);
            return Some(id);
        }
        let st = self.state();
        let vars = st.vars.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(vid) = vars.var_of(t) {
            let mut g = self.graph.lock().unwrap_or_else(|e| e.into_inner());
            return Some(g.var_node(vid, t));
        }
        None
    }

    fn push(&self, node: Node) -> usize {
        self.graph
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(node)
    }
}

/// Gradients of one `backward` call, keyed by variable id.
#[derive(Debug, Default)]
pub struct Grads {
    pub(crate) grads: HashMap<usize, Arc<TensorVal>>,
}

// ---- recording -------------------------------------------------------------------------------------

/// Build the [`Op`] of a `std.tensor` call, or `None` when the op has no adjoint.
#[allow(clippy::type_complexity)]
fn op_of(path: &str, args: &[Value]) -> Result<Option<(Op, Vec<Arc<TensorVal>>)>, RuntimeError> {
    use BinOp::{Add, Div, Mul, Sub};
    use UnOp::{
        Acos, Asin, Atan, Cbrt, Cos, Cosh, Exp, Ln, Relu, Sigmoid, Sign, Silu, Sin, Sinh, Tanh,
    };
    let name = path.rsplit("::").next().unwrap_or(path);
    let scalar = |v: &Value| -> Result<f64, RuntimeError> {
        match v {
            Value::Float(x) => Ok(*x),
            Value::Int(i) => Ok(*i as f64),
            other => err(format!(
                "std.autograd: expected a number, found {}",
                other.type_name()
            )),
        }
    };
    let tensor = |v: &Value| want_tensor(v);
    let (op, inputs): (Op, Vec<Arc<TensorVal>>) = match name {
        "add" | "sub" | "mul" | "div" => {
            let (a, b) = (tensor(&args[0])?, tensor(&args[1])?);
            let op = match name {
                "add" => Add,
                "sub" => Sub,
                "mul" => Mul,
                _ => Div,
            };
            (Op::Binary(op), vec![a, b])
        }
        "scale" => (Op::Scale(scalar(&args[1])?), vec![tensor(&args[0])?]),
        "relu" | "sigmoid" | "tanh" | "silu" | "sin" | "cos" | "exp" | "ln" | "asin" | "acos"
        | "atan" | "sinh" | "cosh" | "cbrt" | "sign" => {
            let u = match name {
                "relu" => Relu,
                "sigmoid" => Sigmoid,
                "tanh" => Tanh,
                "silu" => Silu,
                "sin" => Sin,
                "cos" => Cos,
                "exp" => Exp,
                "ln" => Ln,
                "asin" => Asin,
                "acos" => Acos,
                "atan" => Atan,
                "sinh" => Sinh,
                "cosh" => Cosh,
                "cbrt" => Cbrt,
                _ => Sign,
            };
            (Op::Unary(u), vec![tensor(&args[0])?])
        }
        "gelu" => (
            Op::Gelu {
                approximate: args
                    .get(1)
                    .map(|v| matches!(v, Value::Bool(true)))
                    .unwrap_or(false),
            },
            vec![tensor(&args[0])?],
        ),
        "softmax" => {
            let x = tensor(&args[0])?;
            let axis = normalize_axis(
                "std.autograd.softmax",
                args.get(1).map(scalar).transpose()?.unwrap_or(-1.0) as i64,
                x.shape.len(),
            )?;
            let mask = match args.get(2) {
                Some(Value::Tensor(t)) => Some(t.clone()),
                _ => None,
            };
            let mut inputs = vec![x];
            if let Some(m) = &mask {
                inputs.push(m.clone());
            }
            (
                Op::Softmax {
                    axis,
                    mask: mask.clone(),
                },
                inputs,
            )
        }
        "sum" | "mean" | "max" | "argmax" => {
            let x = tensor(&args[0])?;
            let axis = args
                .get(1)
                .map(scalar)
                .transpose()?
                .map(|a| normalize_axis("std.autograd", a as i64, x.shape.len()))
                .transpose()?;
            let keepdims = args
                .get(2)
                .map(|v| match v {
                    Value::Bool(b) => Ok(*b),
                    other => err(format!(
                        "std.autograd: expected Bool for keepdims, found {}",
                        other.type_name()
                    )),
                })
                .transpose()?
                .unwrap_or(false);
            let op = match name {
                "sum" => ReduceOp::Sum,
                "mean" => ReduceOp::Mean,
                "max" => ReduceOp::Max,
                _ => ReduceOp::Argmax,
            };
            (Op::Reduce { op, axis, keepdims }, vec![x])
        }
        "masked_fill" => {
            let x = tensor(&args[0])?;
            let mask = tensor(&args[1])?;
            (Op::MaskedFill { mask: mask.clone() }, vec![x, mask])
        }
        "rms_norm" | "layer_norm" => {
            let x = tensor(&args[0])?;
            let eps = scalar(&args[1])?;
            let axis = normalize_axis(
                "std.autograd",
                args.get(2).map(scalar).transpose()?.unwrap_or(-1.0) as i64,
                x.shape.len(),
            )?;
            let weight = match args.get(3) {
                Some(Value::Tensor(t)) => Some(t.clone()),
                _ => None,
            };
            let bias = match args.get(4) {
                Some(Value::Tensor(t)) if name == "layer_norm" => Some(t.clone()),
                _ => None,
            };
            let unit = || Arc::new(TensorVal::from_f32(vec![1], vec![1.0]));
            let mut inputs = vec![x];
            if bias.is_some() && weight.is_none() {
                inputs.push(unit()); // placeholder so shapes[1] is always the weight
            } else if let Some(w) = &weight {
                inputs.push(w.clone());
            }
            if let Some(b) = &bias {
                inputs.push(b.clone());
            }
            (
                Op::Norm {
                    op: if name == "rms_norm" {
                        NormOp::Rms
                    } else {
                        NormOp::Layer
                    },
                    eps,
                    axis,
                    weight: weight
                        .clone()
                        .or_else(|| if bias.is_some() { Some(unit()) } else { None }),
                    bias: bias.clone(),
                },
                inputs,
            )
        }
        "matmul" => (Op::MatMul, vec![tensor(&args[0])?, tensor(&args[1])?]),
        "transpose" => {
            let x = tensor(&args[0])?;
            let d0 = normalize_axis(
                "std.autograd.transpose",
                args.get(1).map(scalar).transpose()?.unwrap_or(-2.0) as i64,
                x.shape.len(),
            )?;
            let d1 = normalize_axis(
                "std.autograd.transpose",
                args.get(2).map(scalar).transpose()?.unwrap_or(-1.0) as i64,
                x.shape.len(),
            )?;
            (Op::Transpose { d0, d1 }, vec![x])
        }
        "concat" => {
            let Value::Vec(items) = &args[0] else {
                return err("std.autograd.concat: expected a list of tensors");
            };
            let items = items.snapshot();
            let axis = normalize_axis(
                "std.autograd.concat",
                want_int(&args[1])?,
                want_tensor(&items[0])?.shape.len(),
            )?;
            let tensors = items
                .iter()
                .map(want_tensor)
                .collect::<Result<Vec<_>, _>>()?;
            let shapes = tensors.iter().map(|t| t.shape.clone()).collect();
            (Op::Concat { axis, shapes }, tensors)
        }
        "reshape" => (Op::Reshape, vec![tensor(&args[0])?]),
        "to_f16" | "to_bf16" | "to_f32" | "to_f64" => (Op::Cast, vec![tensor(&args[0])?]),
        "dot" => (Op::Dot, vec![tensor(&args[0])?, tensor(&args[1])?]),
        "top_k" | "sample" => {
            return err(format!(
                "std.autograd: operation `{name}` is not differentiable"
            ));
        }
        _ => return Ok(None),
    };
    Ok(Some((op, inputs)))
}

/// Record a `std.tensor` call onto the active tape, if any operand is traced.
pub(crate) fn record(
    state: &Arc<AutogradState>,
    path: &str,
    args: &[Value],
    out: &Value,
) -> Result<(), RuntimeError> {
    let Some(scope) = state.active() else {
        return Ok(());
    };
    #[cfg(feature = "cuda")]
    if matches!(out, Value::Native(Native::DeviceTensor(_))) {
        return state.cuda.record(path, args, out);
    }
    let tape = match scope {
        Scope::Tape(t) | Scope::Local(t) => t,
        Scope::NoGrad => return Ok(()),
    };
    if tape
        .graph
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .consumed
    {
        return Ok(());
    }
    let Some((op, input_tensors)) = op_of(path, args)? else {
        return Ok(());
    };
    let out_dtype = match out {
        Value::Tensor(t) => DType::from_tensor(t)?,
        Value::Float(_) | Value::Int(_) => {
            let mut d = DType::F32;
            for t in &input_tensors {
                if let Ok(dt) = DType::from_tensor(t)
                    && dt.is_float()
                {
                    d = dt.acc();
                }
            }
            d
        }
        _ => return Ok(()),
    };
    let resolved: Vec<Option<usize>> = input_tensors
        .iter()
        .map(|t| tape.input(t, out_dtype))
        .collect();
    if resolved.iter().all(Option::is_none) {
        return Ok(());
    }
    if matches!(
        op,
        Op::Reduce {
            op: ReduceOp::Argmax,
            ..
        }
    ) {
        return err("std.autograd: operation `argmax` is not differentiable");
    }
    let mut node_inputs = Vec::with_capacity(input_tensors.len());
    let mut node_values = Vec::with_capacity(input_tensors.len());
    for (t, id) in input_tensors.iter().zip(resolved) {
        let id = id.unwrap_or_else(|| {
            tape.graph
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .leaf(t, out_dtype)
        });
        node_inputs.push(id);
        node_values.push(t.clone());
    }
    let output = match out {
        Value::Tensor(t) => t.clone(),
        Value::Float(x) => Arc::new(TensorVal::from_f64(vec![1], vec![*x])),
        Value::Int(i) => Arc::new(TensorVal::from_f64(vec![1], vec![*i as f64])),
        _ => return Ok(()),
    };
    let id = tape.push(Node {
        op,
        inputs: node_inputs,
        values: node_values,
        output: output.clone(),
    });
    if let Value::Float(x) = out {
        state
            .scalars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(x.to_bits(), id);
    }
    Ok(())
}

/// Record an explicit `std.autograd` op (mse/bce/cross_entropy).
fn record_explicit(
    tape: &Arc<Tape>,
    op: Op,
    inputs: Vec<Arc<TensorVal>>,
    output: Arc<TensorVal>,
    dtype: DType,
) -> Result<(), RuntimeError> {
    if tape
        .graph
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .consumed
    {
        return err(
            "std.autograd.backward: tape was already consumed; pass retain_graph = true or call std.autograd.retain_graph(tape)",
        );
    }
    let resolved: Vec<Option<usize>> = inputs.iter().map(|t| tape.input(t, dtype)).collect();
    if resolved.iter().all(Option::is_none) {
        return Ok(());
    }
    let mut ids = Vec::with_capacity(inputs.len());
    for (t, id) in inputs.iter().zip(resolved) {
        let id = id.unwrap_or_else(|| {
            tape.graph
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .leaf(t, dtype)
        });
        ids.push(id);
    }
    tape.push(Node {
        op,
        inputs: ids,
        values: inputs,
        output,
    });
    Ok(())
}

// ---- shape helpers ---------------------------------------------------------------------------------

fn pad_left(shape: &[usize], rank: usize) -> Vec<usize> {
    let mut out = vec![1; rank];
    out[rank - shape.len()..].copy_from_slice(shape);
    out
}

/// Broadcast `g` from `from` to `to` (right-aligned, NumPy rules).
fn expand(g: &[f64], from: &[usize], to: &[usize]) -> Res<Vec<f64>> {
    let rank = from.len().max(to.len());
    let f = pad_left(from, rank);
    let t = pad_left(to, rank);
    let bs = broadcast_strides(&t, &f);
    let n: usize = t.iter().product();
    Ok((0..n).map(|i| g[flat_at(i, &t, &bs)]).collect())
}

/// Sum `g` (shape `from`) back to the smaller right-aligned shape `to`, pairwise-128 per axis.
#[allow(clippy::needless_range_loop)]
pub(crate) fn unbroadcast(g: &[f64], from: &[usize], to: &[usize]) -> Res<Vec<f64>> {
    if from == to {
        return Ok(g.to_vec());
    }
    let rank = from.len().max(to.len());
    let f = pad_left(from, rank);
    let t = pad_left(to, rank);
    let ts = strides(&t);
    let from_len: usize = f.iter().product();
    let to_len: usize = t.iter().product();
    let mut contribs = vec![Vec::<f64>::new(); to_len.max(1)];
    for i in 0..from_len {
        let c = coords(i, &f);
        let mut idx = 0;
        for a in 0..rank {
            if c[a] < t[a] {
                idx += c[a] * ts[a];
            }
        }
        if let Some(slot) = contribs.get_mut(idx) {
            slot.push(g[i]);
        }
    }
    Ok(contribs.into_iter().map(|v| pairwise_sum(&v)).collect())
}

fn swap_axes(data: &[f64], shape: &[usize], d0: usize, d1: usize) -> Vec<f64> {
    if d0 == d1 {
        return data.to_vec();
    }
    let mut out_shape = shape.to_vec();
    out_shape.swap(d0, d1);
    let in_st = strides(shape);
    let out_st = strides(&out_shape);
    let mut out = vec![0.0; data.len()];
    for i in 0..data.len() {
        let mut c = coords(i, shape);
        c.swap(d0, d1);
        let dst = flat_index(&c, &out_st);
        let src = flat_index(&coords(i, shape), &in_st);
        out[dst] = data[src];
    }
    out
}

/// `(reduced_shape, strides_with_zero_at_axis, axis_step)` for indexing an axis-reduced tensor.
fn axis_layout(shape: &[usize], axis: usize) -> (Vec<usize>, Vec<usize>, usize) {
    let st = strides(shape);
    let step = st[axis];
    let mut reduced = shape.to_vec();
    reduced.remove(axis);
    let mut st0 = st;
    st0[axis] = 0;
    (reduced, st0, step)
}

fn expand_keepdims(g: &[f64], shape: &[usize], axis: usize) -> Res<Vec<f64>> {
    let mut keep = shape.to_vec();
    keep[axis] = 1;
    expand(g, &keep, shape)
}

fn expand_dropdims(g: &[f64], shape: &[usize], axis: usize) -> Res<Vec<f64>> {
    let mut drop = shape.to_vec();
    drop.remove(axis);
    expand(g, &drop, shape)
}

/// Batched matrix multiply in `f64` with RFC 0048 broadcast batch dims and optional vector RHS.
fn matmul_forward(
    a: &[f64],
    a_shape: &[usize],
    b: &[f64],
    b_shape: &[usize],
) -> Res<(Vec<usize>, Vec<f64>)> {
    let a_rank = a_shape.len();
    let b_rank = b_shape.len();
    if a_rank < 2 || b_rank < 1 {
        return err("std.autograd.matmul: need rank >= 2 left and rank >= 1 right operand");
    }
    let (m, k) = (a_shape[a_rank - 2], a_shape[a_rank - 1]);
    let (vector, n, k2) = if b_rank == 1 {
        (true, 1, b_shape[0])
    } else {
        (false, b_shape[b_rank - 1], b_shape[b_rank - 2])
    };
    if k != k2 {
        return err(format!(
            "std.autograd.matmul: inner dimensions {k} and {k2} do not match"
        ));
    }
    let batch = batch_broadcast_shape(
        "std.autograd.matmul",
        &a_shape[..a_rank - 2],
        &b_shape[..b_rank.saturating_sub(2)],
    )?;
    let mut out_shape = batch.clone();
    out_shape.push(m);
    if !vector {
        out_shape.push(n);
    }
    let out_len: usize = out_shape.iter().product();
    let a_strides = strides(a_shape);
    let b_strides = strides(b_shape);
    let a_batch_strides = batch_strides(a_shape, &batch);
    let b_batch_strides = if b_rank >= 2 {
        batch_strides(b_shape, &batch)
    } else {
        vec![0; batch.len()]
    };
    let mut out = vec![0.0f64; out_len];
    for o in 0..(out_len / (m * n)) {
        let bc = coords(o, &batch);
        let ab = flat_index(&bc, &a_batch_strides);
        let bb = flat_index(&bc, &b_batch_strides);
        for i in 0..m {
            for j in 0..n {
                let av = ab + i * a_strides[a_rank - 2];
                let bv = bb + if vector { j } else { j * b_strides[b_rank - 1] };
                out[o * m * n + i * n + j] = pairwise_dot_strided(
                    a,
                    av,
                    a_strides[a_rank - 1],
                    b,
                    bv,
                    if vector { 1 } else { b_strides[b_rank - 2] },
                    k,
                );
            }
        }
    }
    Ok((out_shape, out))
}

fn axis_mean(g: &[f64], shape: &[usize], axis: usize) -> Res<Vec<f64>> {
    let (reduced, st0, step) = axis_layout(shape, axis);
    let len = shape[axis];
    let outer: usize = reduced.iter().product();
    let mut out = Vec::with_capacity(outer);
    for o in 0..outer {
        let base = flat_index(&coords(o, &reduced), &st0);
        let vals: Vec<f64> = (0..len).map(|p| g[base + p * step]).collect();
        out.push(pairwise_sum(&vals) / len.max(1) as f64);
    }
    Ok(out)
}

fn axis_sum(g: &[f64], shape: &[usize], axis: usize) -> Res<Vec<f64>> {
    let mean = axis_mean(g, shape, axis)?;
    Ok(mean
        .into_iter()
        .map(|v| v * shape[axis].max(1) as f64)
        .collect())
}

// ---- adjoints --------------------------------------------------------------------------------------

fn add_grad(g: &mut [Option<Vec<f64>>], id: usize, delta: Vec<f64>) {
    match &mut g[id] {
        Some(v) => {
            for (a, b) in v.iter_mut().zip(delta) {
                *a += b;
            }
        }
        slot => *slot = Some(delta),
    }
}

/// Compute one node's input gradients in `f64`, given its upstream gradient `gi`.
#[allow(clippy::needless_range_loop)]
fn adjoint(node: &Node, gi: &[f64]) -> Res<Vec<Vec<f64>>> {
    let vals: Vec<Vec<f64>> = node.values.iter().map(|v| f64s(v)).collect();
    let shapes: Vec<Vec<usize>> = node.values.iter().map(|v| v.shape.clone()).collect();
    let out_shape = &node.output.shape;
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); node.inputs.len()];

    match &node.op {
        Op::Leaf => {}
        Op::Binary(b) => {
            let xe = expand(&vals[0], &shapes[0], out_shape)?;
            let ye = expand(&vals[1], &shapes[1], out_shape)?;
            let da: Vec<f64> = match b {
                BinOp::Add | BinOp::Sub => gi.to_vec(),
                BinOp::Mul => gi.iter().zip(&ye).map(|(g, v)| g * v).collect(),
                BinOp::Div => gi.iter().zip(&ye).map(|(g, v)| g / v).collect(),
            };
            let db: Vec<f64> = match b {
                BinOp::Add => gi.to_vec(),
                BinOp::Sub => gi.iter().map(|g| -g).collect(),
                BinOp::Mul => gi.iter().zip(&xe).map(|(g, v)| g * v).collect(),
                BinOp::Div => gi
                    .iter()
                    .zip(&xe)
                    .zip(&ye)
                    .map(|((g, a), b)| -g * a / (b * b))
                    .collect(),
            };
            out[0] = unbroadcast(&da, out_shape, &shapes[0])?;
            out[1] = unbroadcast(&db, out_shape, &shapes[1])?;
        }
        Op::Scale(factor) => {
            out[0] = gi.iter().map(|g| g * factor).collect();
        }
        Op::Unary(u) => {
            let x = &vals[0];
            let y = f64s(&node.output);
            let d: Vec<f64> = match u {
                UnOp::Relu => x.iter().map(|v| if *v > 0.0 { 1.0 } else { 0.0 }).collect(),
                UnOp::Sigmoid => y.iter().map(|v| v * (1.0 - v)).collect(),
                UnOp::Tanh => y.iter().map(|v| 1.0 - v * v).collect(),
                UnOp::Silu => x
                    .iter()
                    .zip(&y)
                    .map(|(&v, &s)| {
                        let sig = if v == 0.0 { 0.5 } else { s / v };
                        sig * (1.0 + v * (1.0 - sig))
                    })
                    .collect(),
                UnOp::Sin => x.iter().map(|v| v.cos()).collect(),
                UnOp::Cos => x.iter().map(|v| -v.sin()).collect(),
                UnOp::Exp => y,
                UnOp::Ln => x.iter().map(|v| 1.0 / v).collect(),
                UnOp::Asin => x.iter().map(|v| 1.0 / (1.0 - v * v).sqrt()).collect(),
                UnOp::Acos => x.iter().map(|v| -1.0 / (1.0 - v * v).sqrt()).collect(),
                UnOp::Atan => x.iter().map(|v| 1.0 / (1.0 + v * v)).collect(),
                UnOp::Sinh => x.iter().map(|v| v.cosh()).collect(),
                UnOp::Cosh => x.iter().map(|v| v.sinh()).collect(),
                UnOp::Cbrt => x
                    .iter()
                    .map(|v| {
                        let c = v.cbrt();
                        if c == 0.0 { 0.0 } else { 1.0 / (3.0 * c * c) }
                    })
                    .collect(),
                UnOp::Sign => vec![0.0; x.len()],
            };
            out[0] = gi.iter().zip(d).map(|(g, d)| g * d).collect();
        }
        Op::Gelu { approximate } => {
            let x = &vals[0];
            let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
            let inv_sqrt2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
            let d: Vec<f64> = if *approximate {
                let k = 0.797_884_693_183_854_8_f64;
                x.iter()
                    .map(|&v| {
                        let inner = k * (v + 0.044_715 * v * v * v);
                        let t = inner.tanh();
                        let dt = k * (1.0 + 3.0 * 0.044_715 * v * v) * (1.0 - t * t);
                        0.5 * (1.0 + t) + 0.5 * v * dt
                    })
                    .collect()
            } else {
                x.iter()
                    .map(|&v| {
                        0.5 * (1.0 + erf_f64(v * inv_sqrt2))
                            + v * inv_sqrt2pi * (-0.5 * v * v).exp()
                    })
                    .collect()
            };
            out[0] = gi.iter().zip(d).map(|(g, d)| g * d).collect();
        }
        Op::Softmax { axis, mask } => {
            let y = f64s(&node.output);
            let g_full = gi.to_vec();
            let prod: Vec<f64> = g_full.iter().zip(&y).map(|(a, b)| a * b).collect();
            let dot_small = axis_sum(&prod, out_shape, *axis)?;
            let dot_full = expand_keepdims(&dot_small, out_shape, *axis)?;
            let mut dx: Vec<f64> = y
                .iter()
                .zip(&g_full)
                .zip(&dot_full)
                .map(|((&v, &g), &d)| v * (g - d))
                .collect();
            if let Some(m) = mask {
                let mk = gather_mask("std.autograd.softmax", out_shape, m)?;
                for (v, blocked) in dx.iter_mut().zip(mk) {
                    if blocked {
                        *v = 0.0;
                    }
                }
            }
            out[0] = dx;
        }
        Op::Reduce { op, axis, keepdims } => {
            let x = &vals[0];
            let sx = &shapes[0];
            out[0] = match op {
                ReduceOp::Sum => match axis {
                    Some(a) => {
                        if *keepdims {
                            expand(gi, out_shape, sx)?
                        } else {
                            expand_dropdims(gi, sx, *a)?
                        }
                    }
                    None => vec![gi[0]; x.len()],
                },
                ReduceOp::Mean => {
                    let n = match axis {
                        Some(a) => sx[*a].max(1),
                        None => x.len().max(1),
                    };
                    let e: Vec<f64> = match axis {
                        Some(a) => {
                            if *keepdims {
                                expand(gi, out_shape, sx)?
                            } else {
                                expand_dropdims(gi, sx, *a)?
                            }
                        }
                        None => vec![gi[0]; x.len()],
                    };
                    e.into_iter().map(|v| v / n as f64).collect()
                }
                ReduceOp::Max => {
                    let mut dx = vec![0.0; x.len()];
                    match axis {
                        Some(a) => {
                            let (reduced, st0, step) = axis_layout(sx, *a);
                            let outer: usize = reduced.iter().product();
                            for o in 0..outer {
                                let base = flat_index(&coords(o, &reduced), &st0);
                                let len = sx[*a];
                                let mut best = 0;
                                for p in 1..len {
                                    if x[base + p * step] > x[base + best * step] {
                                        best = p;
                                    }
                                }
                                dx[base + best * step] = gi[o];
                            }
                        }
                        None => {
                            let mut best = 0;
                            for i in 1..x.len() {
                                if x[i] > x[best] {
                                    best = i;
                                }
                            }
                            dx[best] = gi[0];
                        }
                    }
                    dx
                }
                ReduceOp::Argmax => {
                    return err("std.autograd: operation `argmax` is not differentiable");
                }
            };
        }
        Op::MaskedFill { mask, .. } => {
            let mk = gather_mask("std.autograd.masked_fill", out_shape, mask)?;
            let dx: Vec<f64> = gi
                .iter()
                .zip(mk)
                .map(|(g, blocked)| if blocked { 0.0 } else { *g })
                .collect();
            out[0] = unbroadcast(&dx, out_shape, &shapes[0])?;
        }
        Op::Norm {
            op,
            eps,
            axis,
            weight,
            bias,
        } => {
            let x = &vals[0];
            let sx = &shapes[0];
            let n = sx[*axis].max(1) as f64;
            let w_full = match &weight {
                Some(w) => Some(expand(&f64s(w), &shapes[1], sx)?),
                None => None,
            };
            let eps = *eps;
            match op {
                NormOp::Rms => {
                    let x2: Vec<f64> = x.iter().map(|v| v * v).collect();
                    let mean_sq = axis_mean(&x2, sx, *axis)?;
                    let inv: Vec<f64> = mean_sq.iter().map(|m| 1.0 / (m + eps).sqrt()).collect();
                    let inv3_full = expand_keepdims(
                        &inv.iter().map(|v| v * v * v).collect::<Vec<_>>(),
                        sx,
                        *axis,
                    )?;
                    let rms_full = expand_keepdims(&inv, sx, *axis)?;
                    let gr: Vec<f64> = gi
                        .iter()
                        .zip(w_full.as_ref().unwrap_or(&vec![1.0; x.len()]))
                        .map(|(g, w)| g * w)
                        .collect();
                    let grx: Vec<f64> = gr.iter().zip(x).map(|(a, b)| a * b).collect();
                    let m_grx = expand_keepdims(&axis_mean(&grx, sx, *axis)?, sx, *axis)?;
                    out[0] = gr
                        .iter()
                        .zip(&rms_full)
                        .zip(&inv3_full)
                        .zip(&m_grx)
                        .zip(x)
                        .map(|((((&g, &i), &i3), &m), &v)| i * g - v * i3 * m / n)
                        .collect();
                    if weight.is_some() {
                        let gw: Vec<f64> = gi
                            .iter()
                            .zip(&rms_full)
                            .zip(x)
                            .map(|((g, i), v)| g * v * i)
                            .collect();
                        out[1] = unbroadcast(&gw, sx, &shapes[1])?;
                    }
                }
                NormOp::Layer => {
                    let mean = axis_mean(x, sx, *axis)?;
                    let mean_full = expand_keepdims(&mean, sx, *axis)?;
                    let xc: Vec<f64> = x.iter().zip(&mean_full).map(|(&v, &m)| v - m).collect();
                    let xc2: Vec<f64> = xc.iter().map(|v| v * v).collect();
                    let var = axis_mean(&xc2, sx, *axis)?;
                    let inv: Vec<f64> = var.iter().map(|v| 1.0 / (v + eps).sqrt()).collect();
                    let inv_full = expand_keepdims(&inv, sx, *axis)?;
                    let xhat: Vec<f64> = xc.iter().zip(&inv_full).map(|(a, b)| a * b).collect();
                    let gxc: Vec<f64> = gi
                        .iter()
                        .zip(w_full.as_ref().unwrap_or(&vec![1.0; x.len()]))
                        .map(|(g, w)| g * w)
                        .collect();
                    let m_gxc = expand_keepdims(&axis_mean(&gxc, sx, *axis)?, sx, *axis)?;
                    let prod: Vec<f64> = gxc.iter().zip(&xhat).map(|(a, b)| a * b).collect();
                    let m_prod = expand_keepdims(&axis_mean(&prod, sx, *axis)?, sx, *axis)?;
                    out[0] = inv_full
                        .iter()
                        .zip(&gxc)
                        .zip(&m_gxc)
                        .zip(&xhat)
                        .zip(&m_prod)
                        .map(|((((&i, &g), &mg), &xh), &mp)| i * (g - mg - xh * mp))
                        .collect();
                    if weight.is_some() {
                        let gw: Vec<f64> = gi.iter().zip(&xhat).map(|(g, v)| g * v).collect();
                        out[1] = unbroadcast(&gw, sx, &shapes[1])?;
                    }
                    if bias.is_some() {
                        // bias may be at input index 1 (when weight is None) or 2
                        let bidx = if weight.is_some() { 2 } else { 1 };
                        out[bidx] = unbroadcast(gi, sx, &shapes[bidx])?;
                    }
                }
            }
        }
        Op::MatMul => {
            let (sa, sb) = (&shapes[0], &shapes[1]);
            let a_rank = sa.len();
            let b_rank = sb.len();
            let (m, k) = (sa[a_rank - 2], sa[a_rank - 1]);
            let vector = b_rank == 1;
            let n = if vector { 1 } else { sb[b_rank - 1] };
            let batch = batch_broadcast_shape(
                "std.autograd.matmul",
                &sa[..a_rank - 2],
                &sb[..b_rank.saturating_sub(2)],
            )?;
            let g_mat_shape = if vector {
                let mut s = batch.clone();
                s.push(m);
                s.push(1);
                s
            } else {
                out_shape.clone()
            };
            let b_mat_shape = if vector { vec![k, 1] } else { sb.clone() };
            let mut b_batch_shape = batch.clone();
            b_batch_shape.push(k);
            b_batch_shape.push(n);
            let b_batch = expand(&vals[1], &b_mat_shape, &b_batch_shape)?;
            let b_t = swap_axes(
                &b_batch,
                &b_batch_shape,
                b_batch_shape.len() - 2,
                b_batch_shape.len() - 1,
            );
            let mut b_t_shape = batch.clone();
            b_t_shape.push(n);
            b_t_shape.push(k);
            let (_, da_full) = matmul_forward(gi, &g_mat_shape, &b_t, &b_t_shape)?;
            let mut da_full_shape = batch.clone();
            da_full_shape.push(m);
            da_full_shape.push(k);
            out[0] = unbroadcast(&da_full, &da_full_shape, sa)?;

            let mut a_batch_shape = batch.clone();
            a_batch_shape.push(m);
            a_batch_shape.push(k);
            let a_batch = expand(&vals[0], sa, &a_batch_shape)?;
            let a_t = swap_axes(
                &a_batch,
                &a_batch_shape,
                a_batch_shape.len() - 2,
                a_batch_shape.len() - 1,
            );
            let mut a_t_shape = batch.clone();
            a_t_shape.push(k);
            a_t_shape.push(m);
            let (_, db_full) = matmul_forward(&a_t, &a_t_shape, gi, &g_mat_shape)?;
            out[1] = unbroadcast(&db_full, &b_batch_shape, sb)?;
        }
        Op::Transpose { d0, d1 } => {
            out[0] = swap_axes(gi, out_shape, *d0, *d1);
        }
        Op::Concat { axis, shapes } => {
            let out_len: usize = out_shape.iter().product();
            let mut offsets = Vec::with_capacity(shapes.len());
            let mut offset = 0usize;
            for s in shapes {
                offsets.push(offset);
                offset += s[*axis];
            }
            for (i, s) in shapes.iter().enumerate() {
                let lo = offsets[i];
                let hi = lo + s[*axis];
                let mut part = Vec::with_capacity(s.iter().product::<usize>());
                for flat in 0..out_len {
                    let c = coords(flat, out_shape);
                    if c[*axis] >= lo && c[*axis] < hi {
                        part.push(gi[flat]);
                    }
                }
                out[i] = part;
            }
        }
        Op::Reshape => out[0] = gi.to_vec(),
        Op::Cast => out[0] = unbroadcast(gi, out_shape, &shapes[0])?,
        Op::Dot => {
            let g = gi.first().copied().unwrap_or(1.0);
            out[0] = vals[1].iter().map(|v| g * v).collect();
            out[1] = vals[0].iter().map(|v| g * v).collect();
        }
        Op::Mse => {
            let x = &vals[0];
            let y = &vals[1];
            let n = x.len().max(1) as f64;
            let seed = gi.first().copied().unwrap_or(1.0);
            let d: Vec<f64> = x
                .iter()
                .zip(y)
                .map(|(a, b)| 2.0 * (a - b) / n * seed)
                .collect();
            out[0] = d.clone();
            out[1] = d.iter().map(|v| -v).collect();
        }
        Op::Bce => {
            let x = &vals[0];
            let y = &vals[1];
            let n = x.len().max(1) as f64;
            let seed = gi.first().copied().unwrap_or(1.0);
            let d: Vec<f64> = x
                .iter()
                .zip(y)
                .map(|(a, b)| {
                    let p = a.clamp(1e-7, 1.0 - 1e-7);
                    (p - b) / (p * (1.0 - p)) / n * seed
                })
                .collect();
            out[0] = d.clone();
            out[1] = d.iter().map(|v| -v).collect();
        }
        Op::CrossEntropy { ignore_index } => {
            let x = &vals[0];
            let labels = &vals[1];
            let c = shapes[0].last().copied().unwrap_or(0);
            let seed = gi.first().copied().unwrap_or(1.0);
            let counted = labels
                .iter()
                .filter(|&&l| ignore_index.is_none_or(|ig| l as i64 != ig))
                .count();
            let denom = counted.max(1) as f64;
            let mut d = vec![0.0; x.len()];
            for (r, row) in x.chunks(c).enumerate() {
                let label = labels[r] as i64;
                if ignore_index.is_some_and(|ig| label == ig) {
                    continue;
                }
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = pairwise_sum(&e);
                let label = label as usize;
                for j in 0..c {
                    d[r * c + j] = (e[j] / sum - if j == label { 1.0 } else { 0.0 }) / denom * seed;
                }
            }
            out[0] = d;
        }
        Op::Checkpoint { .. } => {
            return err("std.autograd.checkpoint: segment was not recomputed during backward");
        }
    }
    Ok(out)
}

// ---- checkpoint ------------------------------------------------------------------------------------

fn replay_segment(
    interp: &Interp,
    captures: &[(usize, Arc<TensorVal>)],
    closure: &Value,
) -> Res<(Value, Arc<Tape>)> {
    let local = Tape::checkpoint_replay(&interp.autograd, captures);
    let out = interp
        .autograd
        .with_active(Scope::Local(local.clone()), || {
            interp.apply(
                closure,
                vec![Value::Native(Native::AutoTape(local.clone()))],
            )
        })?;
    Ok((out, local))
}

fn local_output_node(local: &Arc<Tape>, out: &Value, state: &AutogradState) -> Res<usize> {
    let g = local.graph.lock().unwrap_or_else(|e| e.into_inner());
    match out {
        Value::Tensor(t) => g.node_of(t).ok_or_else(|| {
            RuntimeError::new("std.autograd.checkpoint: segment output was not recorded")
        }),
        Value::Float(x) => state
            .scalars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&x.to_bits())
            .copied()
            .ok_or_else(|| {
                RuntimeError::new("std.autograd.checkpoint: segment output was not recorded")
            }),
        other => err(format!(
            "std.autograd.checkpoint: segment must return a differentiable tensor, found {}",
            other.type_name()
        )),
    }
}

#[allow(clippy::collapsible_if)]
fn checkpoint_adjoint(
    interp: &Interp,
    captures: &[(usize, Arc<TensorVal>)],
    closure: &Value,
    seed: &[f64],
) -> Res<Vec<(usize, Vec<f64>)>> {
    let (out, local) = replay_segment(interp, captures, closure)?;
    let lid = local_output_node(&local, &out, &local.state())?;
    let g = local.graph.lock().unwrap_or_else(|e| e.into_inner());
    let n = g.nodes.len();
    let mut grads: Vec<Option<Vec<f64>>> = vec![None; n];
    grads[lid] = Some(seed.to_vec());
    for i in (0..n).rev() {
        let Some(gi) = grads[i].clone() else { continue };
        let dx = adjoint(&g.nodes[i], &gi)?;
        for (j, d) in dx.into_iter().enumerate() {
            if let Some(id) = g.nodes[i].inputs.get(j) {
                add_grad(&mut grads, *id, d);
            }
        }
    }
    let mut out_grads = Vec::with_capacity(captures.len());
    for (k, (outer_id, _)) in captures.iter().enumerate() {
        if let Some(Some(id)) = g.capture_ids.get(k) {
            if let Some(d) = grads.get(*id).and_then(|v| v.as_ref()) {
                out_grads.push((*outer_id, d.clone()));
            }
        }
    }
    Ok(out_grads)
}

// ---- backward --------------------------------------------------------------------------------------

pub(crate) fn backward(
    interp: &Interp,
    tape: &Arc<Tape>,
    loss: &Value,
    retain_graph: bool,
    accumulate: bool,
    scale: f64,
) -> Res {
    if !scale.is_finite() {
        return err("std.autograd.backward: scale must be finite");
    }
    let (consumed, retained) = {
        let g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        (
            g.consumed,
            retain_graph || tape.retained.load(Ordering::Relaxed),
        )
    };
    if consumed && !retained {
        return err(
            "std.autograd.backward: tape was already consumed; pass retain_graph = true or call std.autograd.retain_graph(tape)",
        );
    }
    let graph = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
    let lid = match loss {
        Value::Tensor(t) => graph.node_of(t),
        Value::Float(x) => tape
            .state()
            .scalars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&x.to_bits())
            .copied(),
        other => {
            return err(format!(
                "std.autograd.backward: loss must be a Tensor or Float, found {}",
                other.type_name()
            ));
        }
    };
    let Some(lid) = lid else {
        return err("std.autograd.backward: the loss was not computed on this tape");
    };
    let n = graph.nodes.len();
    let mut g: Vec<Option<Vec<f64>>> = vec![None; n];
    g[lid] = Some(vec![scale; graph.nodes[lid].output.len()]);
    for i in (0..n).rev() {
        let Some(gi) = g[i].clone() else { continue };
        let node = &graph.nodes[i];
        if let Op::Checkpoint {
            captures, closure, ..
        } = &node.op
        {
            for (parent, d) in checkpoint_adjoint(interp, captures, closure, &gi)? {
                add_grad(&mut g, parent, d);
            }
            continue;
        }
        let dx = adjoint(node, &gi)?;
        for (j, d) in dx.into_iter().enumerate() {
            if let Some(id) = node.inputs.get(j) {
                add_grad(&mut g, *id, d);
            }
        }
    }
    let st = tape.state();
    let vars = st.vars.lock().unwrap_or_else(|e| e.into_inner());
    let mut result = Grads::default();
    for var in &vars.vars {
        let Some(id) = graph
            .var_ids
            .get(&(Arc::as_ptr(&var.value()) as usize))
            .copied()
        else {
            continue;
        };
        let shape = var.value().shape.clone();
        let dtype = grad_dtype(var.dtype);
        let grad = match g.get(id).and_then(|v| v.as_ref()) {
            Some(d) if var.trainable.load(Ordering::Relaxed) => {
                grad_tensor(d.clone(), shape.clone(), dtype)
            }
            _ => grad_tensor(
                vec![0.0; shape.iter().product::<usize>()],
                shape.clone(),
                dtype,
            ),
        };
        var.set_grad(Some(grad.clone()));
        let mut persistent = tape.grads.lock().unwrap_or_else(|e| e.into_inner());
        if accumulate {
            persistent
                .entry(var.id)
                .and_modify(|prev| {
                    let mut sum = f64s(prev);
                    for (a, b) in sum.iter_mut().zip(f64s(&grad)) {
                        *a += b;
                    }
                    *prev = grad_tensor(sum, shape.clone(), dtype);
                })
                .or_insert(grad.clone());
        } else {
            persistent.insert(var.id, grad.clone());
        }
        result.grads.insert(var.id, persistent[&var.id].clone());
    }
    drop(vars);
    drop(graph);
    if !(retain_graph || tape.retained.load(Ordering::Relaxed)) {
        let mut g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        g.clear();
        g.consumed = true;
        tape.state()
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|scope| !matches!(scope, Scope::Tape(t) if Arc::ptr_eq(t, tape)));
    }
    Ok(Value::Native(Native::AutoGrad(Arc::new(result))))
}

// ---- dispatch --------------------------------------------------------------------------------------

fn explicit_loss(tape: &Arc<Tape>, name: &str, args: &[Value], result: &Ty) -> Res {
    let (a, b) = (want_tensor(&args[0])?, want_tensor(&args[1])?);
    let x = f64s(&a);
    let y = f64s(&b);
    let dtype = crate::tensor::promote("std.autograd", &a, &b)?;
    let (data, op) = match name {
        "mse" => {
            let n = x.len().max(1) as f64;
            let d = x
                .iter()
                .zip(&y)
                .map(|(p, t)| (p - t) * (p - t) / n)
                .collect::<Vec<_>>();
            (pairwise_sum(&d), Op::Mse)
        }
        "bce" => {
            let n = x.len().max(1) as f64;
            let d = x
                .iter()
                .zip(&y)
                .map(|(p, t)| {
                    let p = p.clamp(1e-7, 1.0 - 1e-7);
                    -(t * p.ln() + (1.0 - t) * (1.0 - p).ln()) / n
                })
                .collect::<Vec<_>>();
            (pairwise_sum(&d), Op::Bce)
        }
        "cross_entropy" => {
            let (_, c) = match a.shape.as_slice() {
                [n, c] => (*n, *c),
                _ => return err("std.autograd.cross_entropy: logits need shape [N, C]"),
            };
            let ignore_index = args
                .get(2)
                .map(|v| match v {
                    Value::Int(i) => Ok(Some(*i)),
                    Value::Float(f) => Ok(Some(*f as i64)),
                    _ => err("std.autograd.cross_entropy: ignore_index must be Int"),
                })
                .transpose()?
                .flatten();
            let mut loss = 0.0;
            let mut counted = 0usize;
            for (i, row) in x.chunks(c).enumerate() {
                let label = y[i] as i64;
                if ignore_index.is_some_and(|ig| label == ig) {
                    continue;
                }
                if label < 0 || label as usize >= c {
                    return err(format!(
                        "std.autograd.cross_entropy: class {label} is outside [0, {c})"
                    ));
                }
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = pairwise_sum(&e);
                loss -= (e[label as usize] / sum).max(1e-12).ln();
                counted += 1;
            }
            (
                loss / counted.max(1) as f64,
                Op::CrossEntropy { ignore_index },
            )
        }
        _ => unreachable!(),
    };
    let acc = dtype.acc();
    let out = match cast_f64_to(
        vec![1],
        vec![data],
        if acc == DType::F64 {
            DType::F64
        } else {
            DType::F32
        },
    )? {
        Value::Tensor(t) => t,
        _ => unreachable!(),
    };
    let _ = result;
    record_explicit(tape, op, vec![a, b], out.clone(), acc)?;
    Ok(Value::Tensor(out))
}

pub(crate) fn call(interp: &Interp, path: &str, args: &[Value], result: &Ty) -> Res {
    let name = path.rsplit("::").next().unwrap_or(path);
    let state = &interp.autograd;
    match name {
        "new" if path.contains("Tape") => {
            let t = Tape::new_in(state);
            state.push(Scope::Tape(t.clone()));
            Ok(Value::Native(Native::AutoTape(t)))
        }
        "watch" => {
            let label = want_str(&args[0])?;
            #[cfg(feature = "cuda")]
            if let Value::Native(Native::DeviceTensor(t)) = &args[1] {
                let trainable = args.get(2).map(want_bool).transpose()?.unwrap_or(true);
                let no_decay = args.get(3).map(want_bool).transpose()?.unwrap_or(false);
                let var = state.cuda.watch(&label, t.clone(), trainable, no_decay)?;
                return Ok(Value::Native(Native::CudaVar(var)));
            }
            let t = want_tensor(&args[1])?;
            let trainable = args.get(2).map(want_bool).transpose()?.unwrap_or(true);
            let no_decay = args.get(3).map(want_bool).transpose()?.unwrap_or(false);
            let var = state
                .vars
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .watch(&label, t, trainable, no_decay)?;
            Ok(Value::Native(Native::AutoVar(var)))
        }
        "freeze" => {
            let var = want_var(&args[0])?;
            var.trainable.store(false, Ordering::Relaxed);
            var.set_grad(None);
            Ok(Value::Unit)
        }
        "detach" => {
            #[cfg(feature = "cuda")]
            if let Value::Native(Native::DeviceTensor(t)) = &args[0] {
                return Ok(Value::Native(Native::DeviceTensor(t.clone())));
            }
            let t = want_tensor(&args[0])?;
            Ok(Value::Tensor(Arc::new(TensorVal {
                shape: t.shape.clone(),
                array: t.array.clone(),
                half: t.half,
            })))
        }
        "no_grad" => {
            want_tape(&args[0])?;
            let (Value::Closure(_) | Value::Func(_)) = &args[1] else {
                return err("std.autograd.no_grad: argument 2 must be a function");
            };
            state.with_active(Scope::NoGrad, || interp.apply(&args[1], vec![]))
        }
        "retain_graph" => {
            let tape = want_tape(&args[0])?;
            tape.retained.store(true, Ordering::Relaxed);
            #[cfg(feature = "cuda")]
            tape.cuda_tape.retain();
            Ok(Value::Unit)
        }
        "clear" => {
            let tape = want_tape(&args[0])?;
            #[cfg(feature = "cuda")]
            tape.cuda_tape.clear();
            tape.graph.lock().unwrap_or_else(|e| e.into_inner()).clear();
            tape.grads.lock().unwrap_or_else(|e| e.into_inner()).clear();
            {
                let vars = state.vars.lock().unwrap_or_else(|e| e.into_inner());
                for v in &vars.vars {
                    v.set_grad(None);
                }
            }
            Ok(Value::Unit)
        }
        "backward" => {
            let tape = want_tape(&args[0])?;
            let retain = args.get(2).map(want_bool).transpose()?.unwrap_or(false);
            let accumulate = args.get(3).map(want_bool).transpose()?.unwrap_or(false);
            let scale = args.get(4).map(want_float).transpose()?.unwrap_or(1.0);
            #[cfg(feature = "cuda")]
            if let Value::Native(Native::DeviceTensor(loss)) = &args[1] {
                return crate::cuda::autograd::backward(
                    &tape.cuda_tape,
                    loss,
                    retain,
                    accumulate,
                    scale,
                );
            }
            backward(interp, &tape, &args[1], retain, accumulate, scale)
        }
        "grad" => {
            #[cfg(feature = "cuda")]
            if let (Value::Native(Native::CudaGrads(grads)), Value::Native(Native::CudaVar(var))) =
                (&args[0], &args[1])
            {
                let Some(t) = grads.grads.get(&var.id) else {
                    return err(format!(
                        "std.autograd.grad: no gradient recorded for parameter `{}`; check watch(), freeze() and that loss depends on it",
                        var.name
                    ));
                };
                return Ok(Value::Native(Native::DeviceTensor(t.clone())));
            }
            let grads = want_grads(&args[0])?;
            let var = want_var(&args[1])?;
            let Some(t) = grads.grads.get(&var.id) else {
                return err(format!(
                    "std.autograd.grad: no gradient recorded for parameter `{}`; check watch(), freeze() and that loss depends on it",
                    var.name
                ));
            };
            let current = var.value();
            if t.shape != current.shape {
                return err(format!(
                    "std.autograd.grad: gradient shape {:?} does not match parameter `{}` shape {:?}",
                    t.shape, var.name, current.shape
                ));
            }
            if DType::from_tensor(t)? != grad_dtype(var.dtype) {
                return err(format!(
                    "std.autograd.grad: gradient dtype {} does not match expected {} for `{}`",
                    DType::from_tensor(t)?.name(),
                    grad_dtype(var.dtype).name(),
                    var.name
                ));
            }
            let _ = result;
            Ok(Value::Tensor(t.clone()))
        }
        "checkpoint" => {
            let tape = want_tape(&args[0])?;
            if matches!(state.active(), Some(Scope::NoGrad)) {
                return err(
                    "std.autograd.no_grad: cannot record differentiable op `checkpoint` inside a no_grad scope",
                );
            }
            let (Value::Closure(_) | Value::Func(_)) = &args[1] else {
                return err("std.autograd.checkpoint: argument 2 must be a segment function");
            };
            let local = Tape::checkpoint_forward(state, tape.clone());
            let seg_out = state.with_active(Scope::Local(local.clone()), || {
                interp.apply(
                    &args[1],
                    vec![Value::Native(Native::AutoTape(local.clone()))],
                )
            })?;
            let out_tensor = match &seg_out {
                Value::Tensor(t) => t.clone(),
                other => {
                    return err(format!(
                        "std.autograd.checkpoint: segment must return a differentiable tensor, found {}",
                        other.type_name()
                    ));
                }
            };
            let captures = local
                .captures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .clone();
            let inputs = captures.iter().map(|(id, _)| *id).collect();
            let values = captures.iter().map(|(_, t)| t.clone()).collect();
            tape.push(Node {
                op: Op::Checkpoint {
                    captures,
                    closure: args[1].clone(),
                },
                inputs,
                values,
                output: out_tensor.clone(),
            });
            Ok(seg_out)
        }
        "mse" | "bce" | "cross_entropy" => match state.active() {
            Some(Scope::Tape(t) | Scope::Local(t)) => explicit_loss(&t, name, args, result),
            _ => explicit_loss(&Tape::new_in(state), name, args, result),
        },
        _ => err(format!("std.autograd has no function `{name}`")),
    }
}

pub(crate) fn method(interp: &Interp, receiver: &Value, name: &str, args: &[Value]) -> Res {
    match receiver {
        Value::Native(Native::AutoTape(t)) => match name {
            "backward" => {
                let retain = args.get(1).map(want_bool).transpose()?.unwrap_or(false);
                let accumulate = args.get(2).map(want_bool).transpose()?.unwrap_or(false);
                let scale = args.get(3).map(want_float).transpose()?.unwrap_or(1.0);
                #[cfg(feature = "cuda")]
                if let Value::Native(Native::DeviceTensor(loss)) = &args[0] {
                    return crate::cuda::autograd::backward(
                        &t.cuda_tape,
                        loss,
                        retain,
                        accumulate,
                        scale,
                    );
                }
                backward(interp, t, &args[0], retain, accumulate, scale)
            }
            "retain_graph" => {
                t.retained.store(true, Ordering::Relaxed);
                Ok(Value::Unit)
            }
            "clear" => call(
                interp,
                "std::autograd::clear",
                std::slice::from_ref(receiver),
                &Ty::Unit,
            ),
            "checkpoint" => call(
                interp,
                "std::autograd::checkpoint",
                &[receiver.clone(), args[0].clone()],
                &Ty::Unknown,
            ),
            _ => err(format!("Tape has no method `{name}`")),
        },
        Value::Native(Native::AutoVar(v)) => match name {
            "value" => Ok(Value::Tensor(v.value())),
            "requires_grad" => Ok(Value::Bool(v.trainable.load(Ordering::Relaxed))),
            "freeze" => {
                v.trainable.store(false, Ordering::Relaxed);
                v.set_grad(None);
                Ok(Value::Unit)
            }
            "name" => Ok(Value::str(v.name.clone())),
            _ => err(format!("Var has no method `{name}`")),
        },
        Value::Native(Native::AutoGrad(g)) => match name {
            "get" => {
                let label = want_str(&args[0])?;
                let var = interp
                    .autograd
                    .vars
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .vars
                    .iter()
                    .find(|v| v.name == label)
                    .cloned();
                let Some(var) = var else {
                    return err(format!(
                        "std.autograd.grad: no gradient recorded for parameter `{label}`"
                    ));
                };
                match g.grads.get(&var.id) {
                    Some(t) => Ok(Value::Tensor(t.clone())),
                    None => err(format!(
                        "std.autograd.grad: no gradient recorded for parameter `{label}`"
                    )),
                }
            }
            _ => err(format!("Grads has no method `{name}`")),
        },
        #[cfg(feature = "cuda")]
        Value::Native(Native::CudaVar(v)) => match name {
            "value" => Ok(Value::Native(Native::DeviceTensor(v.value()))),
            "requires_grad" => Ok(Value::Bool(v.trainable.load(Ordering::Relaxed))),
            "freeze" => {
                v.trainable.store(false, Ordering::Relaxed);
                v.set_grad(None);
                Ok(Value::Unit)
            }
            "name" => Ok(Value::str(v.name.clone())),
            _ => err(format!("Var has no method `{name}`")),
        },
        #[cfg(feature = "cuda")]
        Value::Native(Native::CudaGrads(g)) => match name {
            "get" => {
                let label = want_str(&args[0])?;
                let vars = interp
                    .autograd
                    .cuda
                    .vars
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let Some(var) = vars.vars.iter().find(|v| v.name == label) else {
                    return err(format!(
                        "std.autograd.grad: no gradient recorded for parameter `{label}`"
                    ));
                };
                match g.grads.get(&var.id) {
                    Some(t) => Ok(Value::Native(Native::DeviceTensor(t.clone()))),
                    None => err(format!(
                        "std.autograd.grad: no gradient recorded for parameter `{label}`"
                    )),
                }
            }
            _ => err(format!("Grads has no method `{name}`")),
        },
        _ => err("std.autograd: unsupported receiver"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Interp;

    const PROGRAM: &str = r#"
fn block(x: Tensor[f32, 2, 4], w: Tensor[f32, 4, 4]) -> Tensor[f32, 2, 4]:
    std.tensor.relu(std.tensor.matmul(x, w))

fn setup() -> (Tensor[f32, 2, 4], Tensor[f32, 4, 4], Tensor[f32, 4, 4], Tensor[f32, 4, 4], Tensor[f32, 4, 4]):
    let x: Tensor[f32, 2, 4] = std.tensor.from_rows([[0.1, 0.2, -0.3, 0.4], [-0.5, 0.6, 0.7, -0.8]])
    let w1: Tensor[f32, 4, 4] = std.nn.init(42, 1)
    let w2: Tensor[f32, 4, 4] = std.nn.init(42, 2)
    let w3: Tensor[f32, 4, 4] = std.nn.init(42, 3)
    let w4: Tensor[f32, 4, 4] = std.nn.init(42, 4)
    (x, w1, w2, w3, w4)

fn forward_plain() -> f32:
    let (x, w1, w2, w3, w4) = setup()
    let v1 = std.autograd.watch("w1", w1)
    let v2 = std.autograd.watch("w2", w2)
    let v3 = std.autograd.watch("w3", w3)
    let v4 = std.autograd.watch("w4", w4)
    let tape = std.autograd.Tape.new()
    let a: Tensor[f32, 2, 4] = block(x, w1)
    let b: Tensor[f32, 2, 4] = block(a, w2)
    let c: Tensor[f32, 2, 4] = block(b, w3)
    let d: Tensor[f32, 2, 4] = block(c, w4)
    std.tensor.sum(d)

fn forward_ckpt() -> f32:
    let (x, w1, w2, w3, w4) = setup()
    let v1 = std.autograd.watch("w1", w1)
    let v2 = std.autograd.watch("w2", w2)
    let v3 = std.autograd.watch("w3", w3)
    let v4 = std.autograd.watch("w4", w4)
    let tape = std.autograd.Tape.new()
    let a: Tensor[f32, 2, 4] = std.autograd.checkpoint(tape, t => block(x, w1))
    let b: Tensor[f32, 2, 4] = std.autograd.checkpoint(tape, t => block(a, w2))
    let c: Tensor[f32, 2, 4] = std.autograd.checkpoint(tape, t => block(b, w3))
    let d: Tensor[f32, 2, 4] = std.autograd.checkpoint(tape, t => block(c, w4))
    std.tensor.sum(d)
"#;

    fn run(name: &str) -> (usize, usize, Vec<f64>, std::time::Duration, Arc<Tape>) {
        let (ast, perrs) = telvax_parser::parse(PROGRAM);
        assert!(perrs.is_empty(), "parse: {perrs:?}");
        let (hir, diags) = telvax_hir::lower(&ast.unwrap());
        assert!(
            diags.is_empty(),
            "{:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let interp = Interp::new(hir).unwrap();
        let started = std::time::Instant::now();
        let loss = interp.call(name, vec![]).unwrap();
        let forward = started.elapsed();
        let tape = match interp.autograd.active() {
            Some(Scope::Tape(t)) => t.clone(),
            other => panic!("expected active tape, found {other:?}"),
        };
        let g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        let nodes = g.nodes.len();
        // Bytes held by the graph: input values plus output values of every recorded node.
        let bytes: usize = g
            .nodes
            .iter()
            .map(|n| {
                n.values
                    .iter()
                    .chain(std::iter::once(&n.output))
                    .map(|t| t.array.get_array_memory_size())
                    .sum::<usize>()
            })
            .sum();
        drop(g);
        let t0 = std::time::Instant::now();
        backward(&interp, &tape, &loss, false, false, 1.0).unwrap();
        let step = forward + t0.elapsed();
        let vars = interp
            .autograd
            .vars
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let persistent = tape.grads.lock().unwrap_or_else(|e| e.into_inner());
        let grads = vars
            .vars
            .iter()
            .flat_map(|v| {
                persistent
                    .get(&v.id)
                    .map(|t| t.to_f64_vec())
                    .unwrap_or_default()
            })
            .collect();
        assert_eq!(vars.vars.len(), 4);
        drop(persistent);
        drop(vars);
        (nodes, bytes, grads, step, tape)
    }

    #[test]
    fn checkpoint_reduces_retained_activations_with_bit_parity() {
        let plain = (0..3).map(|_| run("forward_plain")).collect::<Vec<_>>();
        let ckpt = (0..3).map(|_| run("forward_ckpt")).collect::<Vec<_>>();
        let (plain_nodes, plain_bytes, plain_grads, _, _) = &plain[0];
        let (ckpt_nodes, ckpt_bytes, ckpt_grads, _, _) = &ckpt[0];
        let plain_time = plain.iter().map(|r| r.3).min().unwrap();
        let ckpt_time = ckpt.iter().map(|r| r.3).min().unwrap();
        assert_eq!(ckpt_grads.len(), plain_grads.len());
        for (i, (a, b)) in ckpt_grads.iter().zip(plain_grads).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "gradient[{i}] differs");
        }
        assert!(
            *ckpt_nodes < *plain_nodes,
            "nodes: plain {plain_nodes}, checkpointed {ckpt_nodes}"
        );
        assert!(
            *ckpt_bytes < *plain_bytes,
            "retained activation bytes: plain {plain_bytes}, checkpointed {ckpt_bytes}"
        );
        eprintln!(
            "checkpoint: nodes {plain_nodes} -> {ckpt_nodes}, bytes {plain_bytes} -> {ckpt_bytes}, step {plain_time:?} -> {ckpt_time:?}"
        );
    }
}
