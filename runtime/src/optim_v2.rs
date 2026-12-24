//! `std.optim`: optimizers, LR schedules and training controls (RFC 0051, #624).
//!
//! Optimizer slots are flat FP32 tensors keyed by parameter name (`m:<name>`, `v:<name>`,
//! `master:<name>`, `step`), so `Optimizer::state` / `load_state` round-trip through
//! `std.model.save` / `load` (RFC 0054). `AdamW` uses decoupled weight decay and keeps
//! FP32 master copies for `f16`/`bf16` parameters.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use telvax_hir::Ty;

use crate::accum::pairwise_sum;
use crate::autograd::{self, VarRegistry};
use crate::interp::{Interp, RuntimeError};
use crate::tensor::{DType, cast_f64_to, shape_str};
use crate::value::{MapKey, Native, TensorVal, Value};

type Res = Result<Value, RuntimeError>;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn want_tape(v: &Value) -> Result<Arc<autograd::Tape>, RuntimeError> {
    match v {
        Value::Native(Native::AutoTape(t)) => Ok(t.clone()),
        other => err(format!(
            "std.optim: expected a Tape, found {}",
            other.type_name()
        )),
    }
}

fn want_opt(v: &Value) -> Result<Arc<Optimizer>, RuntimeError> {
    match v {
        Value::Native(Native::OptV2(o)) => Ok(o.clone()),
        other => err(format!(
            "std.optim: expected an optimizer, found {}",
            other.type_name()
        )),
    }
}

fn want_schedule(v: &Value) -> Result<Arc<Schedule>, RuntimeError> {
    match v {
        Value::Native(Native::ScheduleV2(s)) => Ok(s.clone()),
        other => err(format!(
            "std.optim: expected a Schedule, found {}",
            other.type_name()
        )),
    }
}

fn want_acc(v: &Value) -> Result<Arc<Accumulator>, RuntimeError> {
    match v {
        Value::Native(Native::AccumulatorV2(a)) => Ok(a.clone()),
        other => err(format!(
            "std.optim: expected an Accumulator, found {}",
            other.type_name()
        )),
    }
}

fn want_float(v: &Value) -> Result<f64, RuntimeError> {
    match v {
        Value::Float(x) => Ok(*x),
        Value::Int(i) => Ok(*i as f64),
        other => err(format!(
            "std.optim: expected a number, found {}",
            other.type_name()
        )),
    }
}

fn want_int(v: &Value) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i),
        other => err(format!(
            "std.optim: expected Int, found {}",
            other.type_name()
        )),
    }
}

fn want_bool(v: &Value) -> Result<bool, RuntimeError> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => err(format!(
            "std.optim: expected Bool, found {}",
            other.type_name()
        )),
    }
}

fn optional(v: Option<&Value>) -> Result<Option<&Value>, RuntimeError> {
    match v {
        None => Ok(None),
        Some(Value::Enum(e)) if e.variant == "None" => Ok(None),
        Some(Value::Enum(e)) if e.variant == "Some" => Ok(e.fields.first()),
        Some(other) => Ok(Some(other)),
    }
}

fn f64s(t: &TensorVal) -> Vec<f64> {
    t.to_f64_vec()
}

fn f32_tensor(shape: Vec<usize>, data: Vec<f64>) -> Arc<TensorVal> {
    let n: usize = shape.iter().product();
    let mut v = data;
    v.resize(n, 0.0);
    match cast_f64_to(shape, v, DType::F32).unwrap_or_else(|_| unreachable!()) {
        Value::Tensor(t) => t,
        _ => unreachable!("f32 tensors always cast successfully"),
    }
}

fn rounded_tensor(shape: Vec<usize>, data: Vec<f64>, dtype: DType) -> Arc<TensorVal> {
    let n: usize = shape.iter().product();
    let mut v = data;
    v.resize(n, 0.0);
    match cast_f64_to(shape, v, dtype).unwrap_or_else(|_| unreachable!()) {
        Value::Tensor(t) => t,
        _ => unreachable!("tensor cast failed"),
    }
}

/// Learning-rate multiplier schedule (0-based `t`).
#[derive(Debug, Clone)]
pub enum ScheduleKind {
    LinearWarmup {
        warmup_steps: i64,
        start_factor: f64,
    },
    Cosine {
        total_steps: i64,
        min_lr: f64,
        warmup_steps: i64,
    },
}

#[derive(Debug)]
pub struct Schedule {
    pub(crate) kind: ScheduleKind,
}

fn linear_warmup_multiplier(t: i64, warmup_steps: i64, start_factor: f64) -> f64 {
    if warmup_steps <= 0 {
        return 1.0;
    }
    start_factor + (1.0 - start_factor) * ((t.max(0) as f64) / warmup_steps as f64).min(1.0)
}

fn cosine_lr(base_lr: f64, min_lr: f64, total_steps: i64, warmup_steps: i64, t: i64) -> f64 {
    if t < 0 {
        return base_lr;
    }
    if warmup_steps > 0 && t < warmup_steps {
        return base_lr * linear_warmup_multiplier(t, warmup_steps, 0.0);
    }
    let denom = (total_steps - warmup_steps).max(1) as f64;
    let progress = ((t - warmup_steps) as f64 / denom).clamp(0.0, 1.0);
    let floor = min_lr.clamp(0.0, base_lr);
    floor + 0.5 * (base_lr - floor) * (1.0 + (std::f64::consts::PI * progress).cos())
}

impl Schedule {
    /// Multiplier on the base learning rate at 0-based step `t`.
    pub(crate) fn multiplier(&self, t: i64) -> f64 {
        match &self.kind {
            ScheduleKind::LinearWarmup {
                warmup_steps,
                start_factor,
            } => linear_warmup_multiplier(t, *warmup_steps, *start_factor),
            ScheduleKind::Cosine {
                total_steps,
                min_lr,
                warmup_steps,
            } => cosine_lr(1.0, *min_lr, *total_steps, *warmup_steps, t),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptKind {
    Sgd,
    Adam,
    AdamW,
}

impl OptKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sgd => "SGD",
            Self::Adam => "Adam",
            Self::AdamW => "AdamW",
        }
    }
}

/// An optimizer with persistent FP32 moment and master-weight slots.
#[derive(Debug)]
pub struct Optimizer {
    pub(crate) kind: OptKind,
    lr: f64,
    momentum: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    loss_scale: f64,
    master_weights: bool,
    schedule: Mutex<Option<Arc<Schedule>>>,
    slots: Mutex<HashMap<String, Arc<TensorVal>>>,
    updates: AtomicU64,
}

impl Optimizer {
    /// Snapshot into the native `AdamW` representation used by `std.checkpoint` and `std.lora`.
    /// The slot key format (`m:<p>`, `v:<p>`, `master:<p>`, `step`) is identical in both modules.
    pub(crate) fn to_adamw(&self) -> Result<crate::optim::AdamW, crate::RuntimeError> {
        if self.kind != OptKind::AdamW {
            return Err(crate::RuntimeError::new(
                "std.checkpoint.State::new: only AdamW optimizers can be checkpointed",
            ));
        }
        let flat: std::collections::BTreeMap<String, crate::value::TensorVal> = self
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(k, v)| (k.clone(), (**v).clone()))
            .collect();
        crate::optim::AdamW::from_flat_state(
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            self.weight_decay,
            self.loss_scale,
            self.master_weights,
            self.updates.load(Ordering::Relaxed),
            &flat,
        )
        .map_err(crate::RuntimeError::new)
    }
}

impl Schedule {
    /// Snapshot into the native `CosineSchedule` representation used by `std.checkpoint`.
    pub(crate) fn to_cosine(&self) -> Option<crate::optim::CosineSchedule> {
        match self.kind {
            ScheduleKind::Cosine {
                total_steps,
                min_lr,
                warmup_steps,
            } => Some(crate::optim::CosineSchedule {
                total_steps: total_steps.max(0) as usize,
                min_lr,
                warmup_steps: warmup_steps.max(0) as usize,
                base_lr: 0.0,
                step: 0,
            }),
            ScheduleKind::LinearWarmup { .. } => None,
        }
    }
}

/// Gradient accumulation across `microsteps` backward calls.
#[derive(Debug)]
pub struct Accumulator {
    microsteps: usize,
    calls: Mutex<usize>,
}

/// What one optimizer step did.
#[derive(Debug)]
pub struct StepReport {
    pub(crate) step: u64,
    pub(crate) lr: f64,
    pub(crate) grad_norm: f64,
    pub(crate) overflow: bool,
}

fn get_slot(slots: &mut HashMap<String, Arc<TensorVal>>, key: &str, shape: &[usize]) -> Vec<f64> {
    match slots.get(key) {
        Some(t) => f64s(t),
        None => vec![0.0; shape.iter().product()],
    }
}

fn put_slot(
    slots: &mut HashMap<String, Arc<TensorVal>>,
    key: &str,
    shape: &[usize],
    data: Vec<f64>,
) {
    slots.insert(key.to_string(), f32_tensor(shape.to_vec(), data));
}

fn grad_norm_of(grads: &HashMap<usize, Arc<TensorVal>>) -> f64 {
    let sq: Vec<f64> = grads
        .values()
        .flat_map(|t| f64s(t).into_iter().map(|v| v * v))
        .collect();
    pairwise_sum(&sq).sqrt()
}

fn transform_grads(tape: &Arc<autograd::Tape>, f: impl Fn(f64) -> f64) -> Result<(), RuntimeError> {
    let mut grads = tape.grads.lock().unwrap_or_else(|e| e.into_inner());
    for t in grads.values_mut() {
        let data: Vec<f64> = f64s(t).into_iter().map(&f).collect();
        *t = rounded_tensor(
            t.shape.clone(),
            data,
            DType::from_tensor(t).unwrap_or(DType::F32),
        );
    }
    let st = tape.state();
    let vars = st.vars.lock().unwrap_or_else(|e| e.into_inner());
    for (id, t) in grads.iter() {
        if let Some(var) = vars.vars.iter().find(|v| v.id == *id) {
            var.set_grad(Some(t.clone()));
        }
    }
    Ok(())
}

pub(crate) fn clip_grad_norm(tape: &Arc<autograd::Tape>, max_norm: f64, eps: f64) -> Res {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return err(format!(
            "std.optim.clip_grad_norm: max_norm must be positive, found {max_norm}"
        ));
    }
    let norm = grad_norm_of(&tape.grads.lock().unwrap_or_else(|e| e.into_inner()));
    let factor = 1.0_f64.min(max_norm / (norm + eps));
    transform_grads(tape, |v| v * factor)?;
    Ok(Value::Float(norm))
}

pub(crate) fn clip_grad_value(tape: &Arc<autograd::Tape>, max_value: f64) -> Res {
    transform_grads(tape, |v| v.clamp(-max_value, max_value))?;
    Ok(Value::Unit)
}

pub(crate) fn step(
    opt: &Arc<Optimizer>,
    tape: &Arc<autograd::Tape>,
    t: Option<i64>,
    accumulator: Option<Arc<Accumulator>>,
) -> Res {
    if let Some(acc) = &accumulator {
        let calls = *acc.calls.lock().unwrap_or_else(|e| e.into_inner());
        if calls < acc.microsteps {
            return err(format!(
                "std.optim.accumulate: expected {} backward calls before step, got {calls}",
                acc.microsteps
            ));
        }
    }
    let schedule = opt
        .schedule
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if schedule.is_some() && t.is_none() {
        return err(format!(
            "std.optim.step: `{}` has a schedule attached; pass the step index `t`",
            opt.kind.name()
        ));
    }
    let ti = t.unwrap_or(0);
    let lr = match &schedule {
        Some(s) => match &s.kind {
            ScheduleKind::LinearWarmup { .. } => opt.lr * s.multiplier(ti),
            ScheduleKind::Cosine {
                total_steps,
                min_lr,
                warmup_steps,
            } => cosine_lr(opt.lr, *min_lr, *total_steps, *warmup_steps, ti),
        },
        None => opt.lr,
    };
    let update = opt.updates.fetch_add(1, Ordering::Relaxed) + 1;
    let update_f = update as f64;

    #[cfg(feature = "cuda")]
    if !tape
        .cuda_tape
        .grads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty()
    {
        let kind = match opt.kind {
            OptKind::Sgd => "SGD",
            OptKind::Adam => "Adam",
            OptKind::AdamW => "AdamW",
        };
        return crate::cuda::autograd::adamw_step(
            &tape.cuda_tape,
            kind,
            lr,
            opt.beta1,
            opt.beta2,
            opt.eps,
            opt.weight_decay,
            opt.loss_scale,
            update,
        );
    }
    let st = tape.state();
    let mut vars = st.vars.lock().unwrap_or_else(|e| e.into_inner());
    let grads = tape.grads.lock().unwrap_or_else(|e| e.into_inner());
    let grad_norm = grad_norm_of(&grads);
    let mut slots = opt.slots.lock().unwrap_or_else(|e| e.into_inner());

    for idx in 0..vars.vars.len() {
        let var = vars.vars[idx].clone();
        let Some(grad) = grads.get(&var.id) else {
            continue;
        };
        let current = var.value();
        let shape = current.shape.clone();
        let dtype = var.dtype;
        let raw_g = f64s(grad);
        if raw_g.len() != shape.iter().product::<usize>() {
            return err(format!(
                "std.optim.step: gradient shape {:?} does not match parameter `{}` shape {}",
                grad.shape,
                var.name,
                shape_str(&shape)
            ));
        }
        let g: Vec<f64> = if opt.loss_scale == 1.0 {
            raw_g
        } else {
            raw_g.into_iter().map(|v| v / opt.loss_scale).collect()
        };
        if g.iter().any(|v| !v.is_finite()) {
            return err(format!(
                "std.optim.step: loss scale overflow in parameter `{}` (inf/nan); reduce loss_scale",
                var.name
            ));
        }

        let use_master = opt.master_weights && matches!(dtype, DType::F16 | DType::BF16);
        let master_key = format!("master:{}", var.name);
        let mut p = if use_master {
            get_slot(&mut slots, &master_key, &shape)
        } else {
            f64s(&current)
        };
        if p.is_empty() && use_master && !slots.contains_key(&master_key) {
            p = f64s(&current);
        }

        let m_key = format!("m:{}", var.name);
        let v_key = format!("v:{}", var.name);
        match opt.kind {
            OptKind::Sgd => {
                let mut velocity = if opt.momentum != 0.0 {
                    get_slot(&mut slots, &v_key, &shape)
                } else {
                    vec![0.0; g.len()]
                };
                for (i, p) in p.iter_mut().enumerate() {
                    if opt.momentum != 0.0 {
                        velocity[i] = opt.momentum * velocity[i] + g[i];
                        *p -= lr * velocity[i];
                    } else {
                        *p -= lr * g[i];
                    }
                }
                if opt.momentum != 0.0 {
                    put_slot(&mut slots, &v_key, &shape, velocity);
                }
            }
            OptKind::Adam | OptKind::AdamW => {
                let mut m = get_slot(&mut slots, &m_key, &shape);
                let mut v = get_slot(&mut slots, &v_key, &shape);
                let c1 = 1.0 - opt.beta1.powf(update_f);
                let c2 = 1.0 - opt.beta2.powf(update_f);
                let wd = if opt.kind == OptKind::AdamW && !var.no_decay {
                    opt.weight_decay
                } else {
                    0.0
                };
                for i in 0..p.len() {
                    m[i] = opt.beta1 * m[i] + (1.0 - opt.beta1) * g[i];
                    v[i] = opt.beta2 * v[i] + (1.0 - opt.beta2) * g[i] * g[i];
                    let mhat = m[i] / c1;
                    let vhat = v[i] / c2;
                    p[i] -= lr * (mhat / (vhat.sqrt() + opt.eps) + wd * p[i]);
                }
                put_slot(&mut slots, &m_key, &shape, m);
                put_slot(&mut slots, &v_key, &shape, v);
                if use_master {
                    put_slot(&mut slots, &master_key, &shape, p.clone());
                }
            }
        }
        let updated = rounded_tensor(shape, p, dtype);
        var.set_value(updated, &mut vars);
        var.set_grad(None);
    }
    drop(slots);
    drop(grads);
    drop(vars);
    tape.grads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    if let Some(acc) = accumulator {
        *acc.calls.lock().unwrap_or_else(|e| e.into_inner()) = 0;
    }
    {
        let mut slots = opt.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.insert("step".to_string(), f32_tensor(vec![1], vec![update as f64]));
    }
    Ok(Value::Native(Native::StepReportV2(Arc::new(StepReport {
        step: update,
        lr,
        grad_norm,
        overflow: false,
    }))))
}

pub(crate) fn state(opt: &Arc<Optimizer>) -> Res {
    let slots = opt.slots.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries = Vec::with_capacity(slots.len());
    for (k, v) in slots.iter() {
        entries.push((MapKey::Str(Arc::from(k.as_str())), Value::Tensor(v.clone())));
    }
    Ok(Value::map(entries))
}

pub(crate) fn load_state(opt: &Arc<Optimizer>, map: &Value, vars: &VarRegistry) -> Res {
    let Value::Map(m) = map else {
        return err("std.optim.AdamW::load_state: expected a Map of tensors");
    };
    let mut new_slots: HashMap<String, Arc<TensorVal>> = HashMap::new();
    for (k, v) in m.entries() {
        let MapKey::Str(name) = k else {
            return err("std.optim.AdamW::load_state: keys must be Text");
        };
        let Value::Tensor(t) = v else {
            return err(format!(
                "std.optim.AdamW::load_state: slot `{name}` must be a Tensor"
            ));
        };
        if DType::from_tensor(&t)? != DType::F32 {
            return err(format!(
                "std.optim.AdamW::load_state: slot `{name}` must be f32"
            ));
        }
        if name.as_ref() != "step"
            && let Some((_, param_name)) = name.rsplit_once(':')
            && let Some(var) = vars.vars.iter().find(|v| v.name == param_name)
        {
            let want = var.value().shape.clone();
            if t.shape != want {
                return err(format!(
                    "std.optim.AdamW::load_state: slot `{name}` shape {} does not match parameter `{}` shape {}",
                    shape_str(&t.shape),
                    var.name,
                    shape_str(&want)
                ));
            }
        }
        new_slots.insert(name.to_string(), t);
    }
    let step_val = new_slots
        .get("step")
        .and_then(|t| f64s(t).first().copied())
        .unwrap_or(0.0);
    *opt.slots.lock().unwrap_or_else(|e| e.into_inner()) = new_slots;
    opt.updates
        .store(step_val.max(0.0) as u64, Ordering::Relaxed);
    Ok(Value::Ok(Box::new(Value::Unit)))
}

fn new_opt(path: &str, args: &[Value]) -> Res {
    if path.contains("LinearWarmup") {
        let warmup_steps = want_int(&args[0])?;
        let start_factor = args.get(1).map(want_float).transpose()?.unwrap_or(0.0);
        return Ok(Value::Native(Native::ScheduleV2(Arc::new(Schedule {
            kind: ScheduleKind::LinearWarmup {
                warmup_steps,
                start_factor,
            },
        }))));
    }
    if path.contains("CosineSchedule") {
        let total_steps = want_int(&args[0])?;
        let min_lr = args.get(1).map(want_float).transpose()?.unwrap_or(0.0);
        let warmup_steps = args.get(2).map(want_int).transpose()?.unwrap_or(0);
        return Ok(Value::Native(Native::ScheduleV2(Arc::new(Schedule {
            kind: ScheduleKind::Cosine {
                total_steps,
                min_lr,
                warmup_steps,
            },
        }))));
    }
    let (kind, lr, beta1, beta2, eps, weight_decay, loss_scale, master_weights) =
        if path.contains("AdamW") {
            let lr = want_float(&args[0])?;
            let b1 = args.get(1).map(want_float).transpose()?.unwrap_or(0.9);
            let b2 = args.get(2).map(want_float).transpose()?.unwrap_or(0.95);
            let eps = args.get(3).map(want_float).transpose()?.unwrap_or(1e-8);
            let wd = args.get(4).map(want_float).transpose()?.unwrap_or(0.0);
            let ls = args.get(5).map(want_float).transpose()?.unwrap_or(1.0);
            let mw = args.get(6).map(want_bool).transpose()?.unwrap_or(true);
            if !(0.0..1.0).contains(&b1) || !(0.0..1.0).contains(&b2) || eps <= 0.0 {
                return err(
                    "std.optim.AdamW.new: beta1 and beta2 must be in [0, 1) and epsilon positive",
                );
            }
            (OptKind::AdamW, lr, b1, b2, eps, wd, ls, mw)
        } else if path.contains("Adam") {
            let lr = want_float(&args[0])?;
            let b1 = args.get(1).map(want_float).transpose()?.unwrap_or(0.9);
            let b2 = args.get(2).map(want_float).transpose()?.unwrap_or(0.999);
            let eps = args.get(3).map(want_float).transpose()?.unwrap_or(1e-8);
            if !(0.0..1.0).contains(&b1) || !(0.0..1.0).contains(&b2) || eps <= 0.0 {
                return err(
                    "std.optim.Adam.new: beta1 and beta2 must be in [0, 1) and epsilon positive",
                );
            }
            (OptKind::Adam, lr, b1, b2, eps, 0.0, 1.0, false)
        } else {
            let lr = want_float(&args[0])?;
            let _momentum = args.get(1).map(want_float).transpose()?.unwrap_or(0.0);
            (OptKind::Sgd, lr, 0.0, 0.0, 0.0, 0.0, 1.0, false)
        };
    Ok(Value::Native(Native::OptV2(Arc::new(Optimizer {
        kind,
        lr,
        momentum: if kind == OptKind::Sgd { beta1 } else { 0.0 },
        beta1,
        beta2,
        eps,
        weight_decay,
        loss_scale,
        master_weights,
        schedule: Mutex::new(None),
        slots: Mutex::new(HashMap::new()),
        updates: AtomicU64::new(0),
    }))))
}

pub(crate) fn call(_interp: &Interp, path: &str, args: &[Value], _result: &Ty) -> Res {
    let name = path.rsplit("::").next().unwrap_or(path);
    match name {
        "new" => new_opt(path, args),
        "step" => {
            let opt = want_opt(&args[0])?;
            let tape = want_tape(&args[1])?;
            let t = optional(args.get(2))?.map(want_int).transpose()?;
            let acc = optional(args.get(3))?.map(want_acc).transpose()?;
            step(&opt, &tape, t, acc)
        }
        "clip_grad_norm" => {
            let tape = want_tape(&args[0])?;
            let max_norm = want_float(&args[1])?;
            let eps = args.get(2).map(want_float).transpose()?.unwrap_or(1e-6);
            clip_grad_norm(&tape, max_norm, eps)
        }
        "clip_grad_value" => {
            let tape = want_tape(&args[0])?;
            let max_value = want_float(&args[1])?;
            clip_grad_value(&tape, max_value)
        }
        "accumulate" => {
            let microsteps = want_int(&args[0])?;
            if microsteps < 1 {
                return err("std.optim.accumulate: microsteps must be positive");
            }
            Ok(Value::Native(Native::AccumulatorV2(Arc::new(
                Accumulator {
                    microsteps: microsteps as usize,
                    calls: Mutex::new(0),
                },
            ))))
        }
        _ => err(format!("std.optim has no function `{name}`")),
    }
}

pub(crate) fn method(interp: &Interp, receiver: &Value, name: &str, args: &[Value]) -> Res {
    match receiver {
        Value::Native(Native::OptV2(o)) => match name {
            "set_schedule" => {
                let s = want_schedule(&args[0])?;
                *o.schedule.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
                Ok(Value::Unit)
            }
            "state" => state(o),
            "load_state" => {
                let vars = interp
                    .autograd
                    .vars
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                load_state(o, &args[0], &vars)
            }
            "step" => {
                let tape = want_tape(&args[0])?;
                let t = optional(args.get(1))?.map(want_int).transpose()?;
                let acc = optional(args.get(2))?.map(want_acc).transpose()?;
                step(o, &tape, t, acc)
            }
            _ => err(format!("Optimizer has no method `{name}`")),
        },
        Value::Native(Native::ScheduleV2(s)) => match name {
            "step" => Ok(Value::Float(s.multiplier(want_int(&args[0])?))),
            _ => err(format!("Schedule has no method `{name}`")),
        },
        Value::Native(Native::AccumulatorV2(a)) => match name {
            "backward" => {
                let tape = want_tape(&args[0])?;
                let scale = 1.0 / a.microsteps as f64;
                autograd::backward(interp, &tape, &args[1], true, true, scale)?;
                *a.calls.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                Ok(Value::Unit)
            }
            "ready" => Ok(Value::Bool(
                *a.calls.lock().unwrap_or_else(|e| e.into_inner()) >= a.microsteps,
            )),
            _ => err(format!("Accumulator has no method `{name}`")),
        },
        Value::Native(Native::StepReportV2(r)) => match name {
            "step" => Ok(Value::Int(r.step as i64)),
            "lr" => Ok(Value::Float(r.lr)),
            "grad_norm" => Ok(Value::Float(r.grad_norm)),
            "overflow" => Ok(Value::Bool(r.overflow)),
            _ => err(format!("StepReport has no method `{name}`")),
        },
        _ => err("std.optim: unsupported receiver"),
    }
}

/// Converts the autograd optimizer into the native LoRA trainer's AdamW view (RFC 0053).
pub(crate) fn to_native_adamw(opt: &Optimizer) -> crate::optim::AdamW {
    let mut o = crate::optim::AdamW::new(
        opt.lr,
        opt.beta1.max(0.9),
        opt.beta2.max(0.95),
        opt.eps.max(1e-8),
        opt.weight_decay,
        opt.loss_scale,
        opt.master_weights,
    )
    .unwrap_or_else(|_| {
        crate::optim::AdamW::new(opt.lr, 0.9, 0.95, 1e-8, 0.0, 1.0, true)
            .expect("valid fallback AdamW")
    });
    o.step = opt.updates.load(std::sync::atomic::Ordering::Relaxed);
    let slots = opt.slots.lock().unwrap_or_else(|e| e.into_inner());
    let mut names = std::collections::BTreeSet::new();
    for key in slots.keys() {
        if let Some((prefix, name)) = key.split_once(':')
            && matches!(prefix, "m" | "v" | "master")
        {
            names.insert(name.to_string());
        }
    }
    for name in names {
        let m = slots
            .get(&format!("m:{name}"))
            .map(|t| crate::autograd::f64s_of(t))
            .unwrap_or_default()
            .into_iter()
            .map(|x| x as f32)
            .collect::<Vec<_>>();
        let v = slots
            .get(&format!("v:{name}"))
            .map(|t| crate::autograd::f64s_of(t))
            .unwrap_or_default()
            .into_iter()
            .map(|x| x as f32)
            .collect::<Vec<_>>();
        let master = slots
            .get(&format!("master:{name}"))
            .map(|t| crate::autograd::f64s_of(t))
            .unwrap_or_default()
            .into_iter()
            .map(|x| x as f32)
            .collect::<Vec<_>>();
        if !m.is_empty() && m.len() == v.len() && m.len() == master.len() {
            o.slots
                .insert(name, crate::optim::AdamSlot { m, v, master });
        }
    }
    o
}

/// Converts a v2 schedule into the native LoRA trainer's CosineSchedule view.
pub(crate) fn to_native_schedule(s: &Schedule, base_lr: f64) -> crate::optim::CosineSchedule {
    match &s.kind {
        ScheduleKind::Cosine {
            total_steps,
            min_lr,
            warmup_steps,
        } => crate::optim::CosineSchedule::new(
            (*total_steps).max(1) as usize,
            *min_lr,
            (*warmup_steps).max(0) as usize,
            base_lr,
        )
        .unwrap_or_else(|_| {
            crate::optim::CosineSchedule::new(1, 0.0, 0, base_lr).expect("valid fallback schedule")
        }),
        ScheduleKind::LinearWarmup { warmup_steps, .. } => crate::optim::CosineSchedule::new(
            (*warmup_steps).max(1) as usize,
            0.0,
            (*warmup_steps).max(0) as usize,
            base_lr,
        )
        .expect("valid warmup schedule"),
    }
}
