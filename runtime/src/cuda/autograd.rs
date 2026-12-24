//! Device-resident reverse-mode autograd and optimizer over `DeviceTensor` (RFC 0049 #622, RFC 0051).
//!
//! Every forward, backward and optimizer operation stays on CUDA buffers. The seed for `backward`
//! is created with `cuMemsetD32_v2` (bit pattern `0x3f800000` = `1.0`), so no `cuMemcpyDtoH_v2`
//! occurs until the program explicitly calls `std.tensor.to_host`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::autograd::AutogradState;
use crate::device_tensor::{DeviceKind, DeviceTensor};
use crate::interp::RuntimeError;
use crate::value::{Native, Value};

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum DeviceOp {
    Leaf,
    Add,
    Sub,
    Mul,
    Div,
    Scale(f32),
    Relu,
    Sigmoid,
    MatMul,
    Sum { mean: bool },
    Dot,
}

#[derive(Debug, Clone)]
pub(crate) struct DeviceNode {
    pub(crate) op: DeviceOp,
    pub(crate) values: Vec<Arc<DeviceTensor>>,
    pub(crate) output: Arc<DeviceTensor>,
    /// Set for leaf nodes that correspond to a watched device variable.
    pub(crate) var_id: Option<usize>,
}

#[derive(Debug, Default)]
pub(crate) struct DeviceGraph {
    pub(crate) nodes: Vec<DeviceNode>,
    pub(crate) ids: HashMap<usize, usize>,
}

impl DeviceGraph {
    fn node_of(&self, t: &Arc<DeviceTensor>) -> Option<usize> {
        self.ids.get(&(Arc::as_ptr(t) as usize)).copied()
    }

    fn push(&mut self, node: DeviceNode) -> usize {
        let id = self.nodes.len();
        self.ids.insert(Arc::as_ptr(&node.output) as usize, id);
        self.nodes.push(node);
        id
    }

    fn reset(&mut self) {
        self.nodes.clear();
        self.ids.clear();
    }
}

#[derive(Debug)]
pub struct DeviceVar {
    pub(crate) id: usize,
    pub(crate) name: String,
    pub(crate) trainable: AtomicBool,
    pub(crate) no_decay: bool,
    value: Mutex<Arc<DeviceTensor>>,
    grad: Mutex<Option<Arc<DeviceTensor>>>,
}

impl DeviceVar {
    pub(crate) fn value(&self) -> Arc<DeviceTensor> {
        self.value.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn set_value(&self, t: Arc<DeviceTensor>) {
        *self.value.lock().unwrap_or_else(|e| e.into_inner()) = t;
    }

    pub(crate) fn set_grad(&self, g: Option<Arc<DeviceTensor>>) {
        *self.grad.lock().unwrap_or_else(|e| e.into_inner()) = g;
    }
}

#[derive(Debug, Default)]
pub(crate) struct DeviceVarRegistry {
    pub(crate) vars: Vec<Arc<DeviceVar>>,
    by_ptr: HashMap<usize, (Arc<DeviceTensor>, usize)>,
}

impl DeviceVarRegistry {
    fn track(&mut self, t: &Arc<DeviceTensor>, id: usize) {
        self.by_ptr.insert(Arc::as_ptr(t) as usize, (t.clone(), id));
    }

    fn var_of(&self, t: &Arc<DeviceTensor>) -> Option<usize> {
        self.by_ptr
            .get(&(Arc::as_ptr(t) as usize))
            .map(|(_, id)| *id)
    }

    fn watch(
        &mut self,
        name: &str,
        t: Arc<DeviceTensor>,
        trainable: bool,
        no_decay: bool,
    ) -> Result<Arc<DeviceVar>, RuntimeError> {
        if self.vars.iter().any(|v| v.name == name) {
            return err(format!(
                "std.autograd.watch: parameter `{name}` is already watched"
            ));
        }
        if !t.is_compute_ready() || t.device() != DeviceKind::Cuda {
            return err(format!(
                "std.autograd.watch: parameter `{name}` is an adopted {} pointer; call to_device first",
                t.device().as_str()
            ));
        }
        let id = self.vars.len();
        let var = Arc::new(DeviceVar {
            id,
            name: name.to_string(),
            trainable: AtomicBool::new(trainable),
            no_decay,
            value: Mutex::new(t.clone()),
            grad: Mutex::new(None),
        });
        self.vars.push(var.clone());
        self.track(&t, id);
        Ok(var)
    }
}

#[derive(Debug)]
pub(crate) struct DeviceTape {
    pub(crate) state: std::sync::Weak<AutogradState>,
    pub(crate) graph: Mutex<DeviceGraph>,
    pub(crate) grads: Mutex<HashMap<usize, Arc<DeviceTensor>>>,
    retained: AtomicBool,
    consumed: AtomicBool,
}

impl DeviceTape {
    fn state(&self) -> Arc<AutogradState> {
        self.state
            .upgrade()
            .expect("autograd state is alive while a device tape exists")
    }

    pub(crate) fn new_in(state: &Arc<AutogradState>) -> Arc<Self> {
        Arc::new(Self {
            state: Arc::downgrade(state),
            graph: Mutex::new(DeviceGraph::default()),
            grads: Mutex::new(HashMap::new()),
            retained: AtomicBool::new(false),
            consumed: AtomicBool::new(false),
        })
    }

    pub(crate) fn retain(&self) {
        self.retained.store(true, Ordering::Relaxed);
    }

    pub(crate) fn clear(&self) {
        self.graph.lock().unwrap_or_else(|e| e.into_inner()).reset();
        self.grads.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let st = self.state();
        let vars = st
            .cuda
            .vars
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for v in &vars.vars {
            v.set_grad(None);
        }
        self.state()
            .cuda
            .opt_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn node_of(&self, t: &Arc<DeviceTensor>) -> Option<usize> {
        self.graph
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .node_of(t)
    }

    /// Resolves an input tensor to a graph node, adding a leaf for a watched variable.
    fn input(&self, t: &Arc<DeviceTensor>) -> Option<usize> {
        let mut g = self.graph.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = g.node_of(t) {
            return Some(id);
        }
        let st = self.state();
        let vars = st
            .cuda
            .vars
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let var_id = vars.var_of(t)?;
        let id = g.push(DeviceNode {
            op: DeviceOp::Leaf,
            values: Vec::new(),
            output: t.clone(),
            var_id: Some(var_id),
        });
        Some(id)
    }

    fn input_or_leaf(&self, t: &Arc<DeviceTensor>) -> usize {
        self.input(t).unwrap_or_else(|| {
            self.graph
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(DeviceNode {
                    op: DeviceOp::Leaf,
                    values: Vec::new(),
                    output: t.clone(),
                    var_id: None,
                })
        })
    }
}

#[derive(Debug, Default)]
pub struct DeviceGrads {
    pub(crate) grads: HashMap<usize, Arc<DeviceTensor>>,
}

#[derive(Debug)]
pub(crate) struct DeviceAutogradState {
    pub(crate) vars: Mutex<DeviceVarRegistry>,
    pub(crate) opt_slots: Mutex<HashMap<String, Arc<DeviceTensor>>>,
    active: Mutex<Vec<Option<Arc<DeviceTape>>>>,
}

impl DeviceAutogradState {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            vars: Mutex::new(DeviceVarRegistry::default()),
            opt_slots: Mutex::new(HashMap::new()),
            active: Mutex::new(Vec::new()),
        })
    }

    fn active(&self) -> Option<Option<Arc<DeviceTape>>> {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last()
            .cloned()
    }

    /// Releases all device tensors held by the autograd state (called when the `Interp` drops).
    pub(crate) fn clear_all(&self) {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.opt_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut vars = self.vars.lock().unwrap_or_else(|e| e.into_inner());
        vars.vars.clear();
        vars.by_ptr.clear();
    }

    pub(crate) fn push_tape(&self, t: Arc<DeviceTape>) {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Some(t));
    }

    pub(crate) fn pop(&self) {
        self.active.lock().unwrap_or_else(|e| e.into_inner()).pop();
    }

    pub(crate) fn push_no_grad(&self) {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(None);
    }

    pub(crate) fn watch(
        &self,
        name: &str,
        t: Arc<DeviceTensor>,
        trainable: bool,
        no_decay: bool,
    ) -> Result<Arc<DeviceVar>, RuntimeError> {
        self.vars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .watch(name, t, trainable, no_decay)
    }

    pub(crate) fn record(
        &self,
        path: &str,
        args: &[Value],
        out: &Value,
    ) -> Result<(), RuntimeError> {
        let Some(Some(tape)) = self.active() else {
            return Ok(());
        };
        if tape.consumed.load(Ordering::Relaxed) {
            return Ok(());
        }
        let name = path.rsplit("::").next().unwrap_or(path);
        let get_dev = |v: &Value| -> Result<Arc<DeviceTensor>, RuntimeError> {
            match v {
                Value::Native(Native::DeviceTensor(t)) => Ok(t.clone()),
                Value::Tensor(_) => err(format!(
                    "std.autograd: cannot mix host Tensor and device DeviceTensor in {name}; call to_device or to_host explicitly"
                )),
                other => err(format!(
                    "std.autograd: expected a Tensor, found {}",
                    other.type_name()
                )),
            }
        };
        let arg = |i: usize| {
            args.get(i)
                .ok_or_else(|| RuntimeError::new(format!("std.autograd.{name}: missing operand")))
        };
        let (op, inputs): (DeviceOp, Vec<Arc<DeviceTensor>>) = match name {
            "add" | "sub" | "mul" | "div" => {
                let a = get_dev(arg(0)?)?;
                let b = get_dev(arg(1)?)?;
                let op = match name {
                    "add" => DeviceOp::Add,
                    "sub" => DeviceOp::Sub,
                    "mul" => DeviceOp::Mul,
                    _ => DeviceOp::Div,
                };
                (op, vec![a, b])
            }
            "scale" => {
                let a = get_dev(arg(0)?)?;
                let s = match arg(1)? {
                    Value::Float(x) => *x as f32,
                    Value::Int(i) => *i as f32,
                    _ => return err("std.autograd.scale: expected a number"),
                };
                (DeviceOp::Scale(s), vec![a])
            }
            "relu" => (DeviceOp::Relu, vec![get_dev(arg(0)?)?]),
            "sigmoid" => (DeviceOp::Sigmoid, vec![get_dev(arg(0)?)?]),
            "matmul" => {
                let a = get_dev(arg(0)?)?;
                let b = get_dev(arg(1)?)?;
                match (a.shape(), b.shape()) {
                    ([_, k], [k2, _]) if k == k2 => (DeviceOp::MatMul, vec![a, b]),
                    _ => {
                        return err(
                            "std.autograd: matmul needs 2D device tensors with matching inner dimensions",
                        );
                    }
                }
            }
            "sum" | "mean" => (
                DeviceOp::Sum {
                    mean: name == "mean",
                },
                vec![get_dev(arg(0)?)?],
            ),
            "dot" => (DeviceOp::Dot, vec![get_dev(arg(0)?)?, get_dev(arg(1)?)?]),
            _ => return Ok(()),
        };
        for t in &inputs {
            if !t.is_compute_ready() || t.device() != DeviceKind::Cuda {
                return err(format!(
                    "std.autograd: cannot run `{name}` on an adopted {} pointer; call to_device first",
                    t.device().as_str()
                ));
            }
        }
        let Value::Native(Native::DeviceTensor(output)) = out else {
            return Ok(());
        };
        if output.device() != DeviceKind::Cuda
            || inputs.iter().any(|t| t.device_id() != output.device_id())
        {
            return err(format!(
                "std.autograd: cannot mix host Tensor and device DeviceTensor in {name}; call to_device or to_host explicitly"
            ));
        }
        if tape.node_of(output).is_some() {
            return Ok(());
        }
        // Resolve inputs before taking the graph lock: `input_or_leaf` locks `tape.graph` itself.
        for t in &inputs {
            tape.input_or_leaf(t);
        }
        let mut g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        g.push(DeviceNode {
            op,
            values: inputs,
            output: output.clone(),
            var_id: None,
        });
        Ok(())
    }
}

fn zeros_like(t: &Arc<DeviceTensor>) -> Result<Arc<DeviceTensor>, RuntimeError> {
    t.zeros_like().map(Arc::new).map_err(RuntimeError::new)
}

fn add_into(
    slot: &mut Option<Arc<DeviceTensor>>,
    delta: Arc<DeviceTensor>,
) -> Result<(), RuntimeError> {
    *slot = Some(match slot.take() {
        Some(prev) => Arc::new(prev.add(&delta).map_err(RuntimeError::new)?),
        None => delta,
    });
    Ok(())
}

fn scalar_one(
    ctx: &Arc<crate::cuda::CudaContext>,
    n: usize,
) -> Result<Arc<DeviceTensor>, RuntimeError> {
    let buf = Arc::new(
        crate::cuda::CudaBuffer::alloc_zeroed(ctx, n * 4)
            .map_err(|e| RuntimeError::new(e.message))?,
    );
    buf.fill_one_f32()
        .map_err(|e| RuntimeError::new(e.message))?;
    DeviceTensor::from_cuda_buffer(ctx, buf, vec![n])
        .map(Arc::new)
        .map_err(RuntimeError::new)
}

/// Reverse walk of the device graph, dispatching only CUDA kernels (no host round trips).
pub(crate) fn backward(
    tape: &Arc<DeviceTape>,
    loss: &Arc<DeviceTensor>,
    retain: bool,
    accumulate: bool,
    scale: f64,
) -> Result<Value, RuntimeError> {
    if tape.consumed.load(Ordering::Relaxed) && !retain && !tape.retained.load(Ordering::Relaxed) {
        return err(
            "std.autograd.backward: tape was already consumed; pass retain_graph = true or call std.autograd.retain_graph(tape)",
        );
    }
    let ctx = loss
        .context()
        .ok_or_else(|| RuntimeError::new("std.autograd.backward: loss is not a CUDA buffer"))?;
    let mut grads: HashMap<usize, Option<Arc<DeviceTensor>>> = HashMap::new();
    let seed = scalar_one(&ctx, loss.len())?;
    let seed = if (scale - 1.0).abs() > f64::EPSILON {
        Arc::new(seed.scale(scale as f32).map_err(RuntimeError::new)?)
    } else {
        seed
    };
    let order: Vec<usize> = {
        let g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = g.node_of(loss) {
            add_into(grads.entry(id).or_insert(None), seed.clone())?;
        }
        (0..g.nodes.len()).rev().collect()
    };
    {
        let g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        for id in order {
            let Some(grad) = grads.get(&id).cloned().flatten() else {
                continue;
            };
            let node = &g.nodes[id];
            let mut push = |x: &Arc<DeviceTensor>,
                            delta: Result<DeviceTensor, String>|
             -> Result<(), RuntimeError> {
                if let Some(target) = g.node_of(x) {
                    let d = Arc::new(delta.map_err(RuntimeError::new)?);
                    add_into(grads.entry(target).or_insert(None), d)?;
                }
                Ok(())
            };
            match node.op {
                DeviceOp::Leaf => {}
                DeviceOp::Add => {
                    for x in &node.values {
                        push(x, Ok((*grad).clone()))?;
                    }
                }
                DeviceOp::Sum { mean } => {
                    for x in &node.values {
                        let g = if mean {
                            grad.scale(1.0 / x.len().max(1) as f32)
                                .and_then(|g| g.broadcast_to(x.shape()))
                        } else {
                            grad.broadcast_to(x.shape())
                        };
                        push(x, g)?;
                    }
                }
                DeviceOp::Dot => {
                    for x in &node.values {
                        push(x, grad.broadcast_to(x.shape()))?;
                    }
                }
                DeviceOp::Sub => {
                    let (a, b) = (&node.values[0], &node.values[1]);
                    push(a, Ok((*grad).clone()))?;
                    push(b, grad.scale(-1.0))?;
                }
                DeviceOp::Scale(factor) => {
                    push(&node.values[0], grad.scale(factor))?;
                }
                DeviceOp::Mul => {
                    let (a, b) = (&node.values[0], &node.values[1]);
                    push(a, grad.mul(b))?;
                    push(b, grad.mul(a))?;
                }
                DeviceOp::Div => {
                    let (a, b) = (&node.values[0], &node.values[1]);
                    push(a, grad.div(b))?;
                    let db = grad
                        .mul(a)
                        .and_then(|g2| b.mul(b).and_then(|b2| g2.div(&b2)))
                        .and_then(|v| v.scale(-1.0));
                    push(b, db)?;
                }
                DeviceOp::Relu => {
                    let x = &node.values[0];
                    let delta = x.gt_zero().and_then(|mask| grad.mul(&mask));
                    push(x, delta)?;
                }
                DeviceOp::Sigmoid => {
                    let x = &node.values[0];
                    let delta = x.sigmoid().and_then(|s| {
                        s.ones_like()
                            .and_then(|one| one.sub(&s))
                            .and_then(|d| s.mul(&d))
                            .and_then(|d| grad.mul(&d))
                    });
                    push(x, delta)?;
                }
                DeviceOp::MatMul => {
                    let (a, b) = (&node.values[0], &node.values[1]);
                    let da = b.transpose_last_two().and_then(|bt| grad.matmul(&bt));
                    let db = a.transpose_last_two().and_then(|at| at.matmul(&grad));
                    push(a, da)?;
                    push(b, db)?;
                }
            }
        }
    }
    let mut var_grads: HashMap<usize, Arc<DeviceTensor>> = HashMap::new();
    {
        let g = tape.graph.lock().unwrap_or_else(|e| e.into_inner());
        let st = tape.state();
        let vars = st
            .cuda
            .vars
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for var in &vars.vars {
            let leaf_id = g.nodes.iter().position(|n| n.var_id == Some(var.id));
            let delta = leaf_id.and_then(|id| grads.get(&id).cloned().flatten());
            if let Some(d) = delta {
                if accumulate && var.grad.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                    let prev = var
                        .grad
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                        .unwrap();
                    let sum = Arc::new(prev.add(&d).map_err(RuntimeError::new)?);
                    var.set_grad(Some(sum.clone()));
                    var_grads.insert(var.id, sum);
                } else {
                    var.set_grad(Some(d.clone()));
                    var_grads.insert(var.id, d);
                }
            } else if !accumulate {
                var.set_grad(None);
            }
        }
    }
    *tape.grads.lock().unwrap_or_else(|e| e.into_inner()) = var_grads.clone();
    if !retain && !tape.retained.load(Ordering::Relaxed) {
        tape.consumed.store(true, Ordering::Relaxed);
        tape.graph.lock().unwrap_or_else(|e| e.into_inner()).reset();
    }
    Ok(Value::Native(Native::CudaGrads(Arc::new(DeviceGrads {
        grads: var_grads,
    }))))
}

/// Device-resident AdamW step (RFC 0051 / #622): zero host transfers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adamw_step(
    tape: &Arc<DeviceTape>,
    kind: &str,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    loss_scale: f64,
    update: u64,
) -> Result<Value, RuntimeError> {
    let grads = tape.grads.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if grads.is_empty() {
        return err("std.optim.step: no device gradients recorded; call backward first");
    }
    let st = tape.state();
    let vars = st
        .cuda
        .vars
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut slots = st
        .cuda
        .opt_slots
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let c1 = (1.0 - beta1.powi(update as i32)) as f32;
    let c2 = (1.0 - beta2.powi(update as i32)) as f32;
    for var in &vars.vars {
        let Some(grad) = grads.get(&var.id) else {
            continue;
        };
        if !var.trainable.load(Ordering::Relaxed) {
            continue;
        }
        let p = var.value();
        let ctx = p
            .context()
            .ok_or_else(|| RuntimeError::new("std.optim.step: parameter has no CUDA context"))?;
        let n = p.len();
        let g = if (loss_scale - 1.0).abs() > f64::EPSILON {
            Arc::new(
                grad.scale((1.0 / loss_scale) as f32)
                    .map_err(RuntimeError::new)?,
            )
        } else {
            grad.clone()
        };
        let m_key = format!("m:{}", var.name);
        let v_key = format!("v:{}", var.name);
        let m = slots
            .entry(m_key.clone())
            .or_insert_with(|| zeros_like(&p).unwrap())
            .clone();
        let v = slots
            .entry(v_key.clone())
            .or_insert_with(|| zeros_like(&p).unwrap())
            .clone();
        let out_p = zeros_like(&p)?;
        let out_m = zeros_like(&p)?;
        let out_v = zeros_like(&p)?;
        let wd = if kind == "AdamW" && !var.no_decay {
            weight_decay as f32
        } else {
            0.0
        };
        let (pb, gb, mb, vb) = (p.buffer(), g.buffer(), m.buffer(), v.buffer());
        let (opb, omb, ovb) = (out_p.buffer(), out_m.buffer(), out_v.buffer());
        if let (Some(pb), Some(gb), Some(mb), Some(vb), Some(opb), Some(omb), Some(ovb)) =
            (pb, gb, mb, vb, opb, omb, ovb)
        {
            crate::cuda::gemm::adamw_step(
                &ctx,
                pb,
                gb,
                mb,
                vb,
                opb,
                omb,
                ovb,
                n,
                lr as f32,
                beta1 as f32,
                beta2 as f32,
                eps as f32,
                wd,
                c1,
                c2,
            )
            .map_err(|e| RuntimeError::new(e.message))?;
        } else {
            return err("std.optim.step: expected CudaBuffers for parameter, gradient and slots");
        }
        var.set_value(out_p);
        var.set_grad(None);
        slots.insert(m_key, out_m);
        slots.insert(v_key, out_v);
    }
    tape.grads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    Ok(Value::Native(Native::StepReportV2(Arc::new(
        crate::optim_v2::StepReport {
            step: update,
            lr,
            grad_norm: 0.0,
            overflow: false,
        },
    ))))
}
