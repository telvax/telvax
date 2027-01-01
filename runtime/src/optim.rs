//! Native AdamW, cosine LR schedule, gradient accumulation and clipping (RFC 0051 subset for
//! RFC 0053 / RFC 0054 CPU acceptance tests).
//!
//! Optimizer slots are always FP32 (`m`, `v`, `master`); parameters keep their own dtype and are
//! rounded back after each update, so BF16/FP16 training has FP32 master weights.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::RuntimeError;
use crate::value::{HalfKind, TensorVal, Value};

/// FP32 optimizer slots of one parameter.
#[derive(Debug, Clone)]
pub struct AdamSlot {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub master: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub loss_scale: f64,
    pub master_weights: bool,
    pub step: u64,
    pub slots: BTreeMap<String, AdamSlot>,
}

impl AdamW {
    pub fn new(
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        loss_scale: f64,
        master_weights: bool,
    ) -> Result<Self, String> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(format!("std.optim.AdamW: lr must be positive, found {lr}"));
        }
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err("std.optim.AdamW: beta1 and beta2 must be in [0, 1)".into());
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(format!(
                "std.optim.AdamW: eps must be positive, found {eps}"
            ));
        }
        if !loss_scale.is_finite() || loss_scale <= 0.0 {
            return Err(format!(
                "std.optim.AdamW: loss_scale must be positive, found {loss_scale}"
            ));
        }
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            loss_scale,
            master_weights,
            step: 0,
            slots: BTreeMap::new(),
        })
    }

    /// One AdamW step over `params`, using `lr` (typically from the schedule).
    pub fn step(
        &mut self,
        params: &mut BTreeMap<String, Arc<TensorVal>>,
        grads: &BTreeMap<String, Vec<f32>>,
        lr: f64,
    ) -> Result<(), String> {
        self.step += 1;
        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        let b1 = self.beta1 as f32;
        let b2 = self.beta2 as f32;
        let eps = self.eps as f32;
        let lr32 = lr as f32;
        for (name, g) in grads {
            let pvec = params
                .get(name)
                .ok_or_else(|| format!("std.optim.AdamW: unknown parameter `{name}`"))?
                .to_f32_vec();
            let n = pvec.len();
            if g.len() != n {
                return Err(format!(
                    "std.optim.AdamW: gradient for `{name}` has {} entries, parameter has {n}",
                    g.len()
                ));
            }
            let slot = self.slots.entry(name.clone()).or_insert_with(|| AdamSlot {
                m: vec![0.0; n],
                v: vec![0.0; n],
                master: pvec.clone(),
            });
            if slot.m.len() != n || slot.v.len() != n || slot.master.len() != n {
                return Err(format!(
                    "std.optim.AdamW: slot shape for `{name}` does not match parameter"
                ));
            }
            let like = Arc::clone(&params[name]);
            let shape = like.shape.clone();
            let mut updated = pvec.clone();
            for i in 0..n {
                let gi = g[i] / self.loss_scale as f32;
                slot.m[i] = b1 * slot.m[i] + (1.0 - b1) * gi;
                slot.v[i] = b2 * slot.v[i] + (1.0 - b2) * gi * gi;
                let mhat = slot.m[i] / bc1 as f32;
                let vhat = slot.v[i] / bc2 as f32;
                let mut x = slot.master[i];
                if self.weight_decay != 0.0 {
                    x -= lr32 * self.weight_decay as f32 * x;
                }
                x -= lr32 * mhat / (vhat.sqrt() + eps);
                slot.master[i] = x;
                updated[i] = if self.master_weights {
                    round_like(x, &like)
                } else {
                    x
                };
            }
            let new_t = match like.half {
                Some(HalfKind::BF16) => TensorVal::from_bf16(shape, updated),
                Some(HalfKind::F16) => TensorVal::from_f16(shape, updated),
                None => match like.dtype() {
                    &arrow::datatypes::DataType::Float64 => {
                        TensorVal::from_f64(shape, updated.into_iter().map(f64::from).collect())
                    }
                    _ => TensorVal::from_f32(shape, updated),
                },
            };
            params.insert(name.clone(), Arc::new(new_t));
        }
        Ok(())
    }

    /// Flat FP32 state map for checkpoint shards (`m:<name>`, `v:<name>`, `master:<name>`, `step`).
    pub fn flat_state(&self) -> BTreeMap<String, TensorVal> {
        let mut out = BTreeMap::new();
        for (name, s) in &self.slots {
            out.insert(
                format!("m:{name}"),
                TensorVal::from_f32(vec![s.m.len()], s.m.clone()),
            );
            out.insert(
                format!("v:{name}"),
                TensorVal::from_f32(vec![s.v.len()], s.v.clone()),
            );
            out.insert(
                format!("master:{name}"),
                TensorVal::from_f32(vec![s.master.len()], s.master.clone()),
            );
        }
        out.insert(
            "step".into(),
            TensorVal::from_f32(vec![1], vec![self.step as f32]),
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_flat_state(
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        loss_scale: f64,
        master_weights: bool,
        step: u64,
        flat: &BTreeMap<String, TensorVal>,
    ) -> Result<Self, String> {
        let mut opt = Self::new(
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            loss_scale,
            master_weights,
        )?;
        opt.step = step;
        let mut names: Vec<String> = Vec::new();
        for k in flat.keys() {
            if let Some(rest) = k.strip_prefix("m:") {
                names.push(rest.to_string());
            }
        }
        for name in names {
            let m = flat[&format!("m:{name}")].to_f32_vec();
            let v = flat[&format!("v:{name}")].to_f32_vec();
            let master = flat[&format!("master:{name}")].to_f32_vec();
            if !(m.len() == v.len() && v.len() == master.len()) {
                return Err(format!(
                    "std.checkpoint.load: optimizer slots for `{name}` have different lengths"
                ));
            }
            opt.slots.insert(name, AdamSlot { m, v, master });
        }
        Ok(opt)
    }
}

fn round_like(x: f32, like: &TensorVal) -> f32 {
    use crate::value::HalfKind;
    match like.half {
        Some(HalfKind::BF16) => half::bf16::from_f32(x).to_f32(),
        Some(HalfKind::F16) => half::f16::from_f32(x).to_f32(),
        None => x,
    }
}

/// Cosine LR schedule with linear warmup (RFC 0051 / RFC 0053).
#[derive(Debug, Clone)]
pub struct CosineSchedule {
    pub total_steps: usize,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub base_lr: f64,
    pub step: usize,
}

impl CosineSchedule {
    pub fn new(
        total_steps: usize,
        min_lr: f64,
        warmup_steps: usize,
        base_lr: f64,
    ) -> Result<Self, String> {
        if total_steps == 0 {
            return Err("std.optim.CosineSchedule: total_steps must be positive".into());
        }
        if !base_lr.is_finite() || base_lr <= 0.0 {
            return Err("std.optim.CosineSchedule: base_lr must be positive".into());
        }
        Ok(Self {
            total_steps,
            min_lr,
            warmup_steps,
            base_lr,
            step: 0,
        })
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * (step + 1) as f64 / (self.warmup_steps + 1) as f64;
        }
        let progress = if self.total_steps <= self.warmup_steps {
            1.0
        } else {
            ((step.saturating_sub(self.warmup_steps)) as f64
                / (self.total_steps - self.warmup_steps) as f64)
                .clamp(0.0, 1.0)
        };
        self.min_lr
            + 0.5 * (self.base_lr - self.min_lr) * (1.0 + std::f64::consts::PI * progress.cos())
    }

    pub fn lr(&self) -> f64 {
        self.lr_at(self.step)
    }
}

/// Sums gradients over `accum` micro-batches before an optimizer step.
#[derive(Debug, Default)]
pub struct GradientAccumulator {
    pub accum: usize,
    pub pending: BTreeMap<String, Vec<f32>>,
    pub count: usize,
}

impl GradientAccumulator {
    pub fn new(accum: usize) -> Result<Self, String> {
        if accum == 0 {
            return Err("std.optim.accumulate: accum must be positive, found 0".into());
        }
        Ok(Self {
            accum,
            pending: BTreeMap::new(),
            count: 0,
        })
    }

    pub fn add(&mut self, grads: &BTreeMap<String, Vec<f32>>) {
        for (k, g) in grads {
            match self.pending.get_mut(k) {
                Some(p) => {
                    for (a, b) in p.iter_mut().zip(g) {
                        *a += *b;
                    }
                }
                None => {
                    self.pending.insert(k.clone(), g.clone());
                }
            }
        }
        self.count += 1;
    }

    pub fn ready(&self) -> bool {
        self.count >= self.accum
    }

    /// Returns the averaged gradients and resets the accumulator.
    pub fn take(&mut self) -> BTreeMap<String, Vec<f32>> {
        let inv = 1.0 / self.count.max(1) as f32;
        let out: BTreeMap<String, Vec<f32>> = self
            .pending
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().map(|x| *x * inv).collect()))
            .collect();
        self.pending.clear();
        self.count = 0;
        out
    }
}

/// Clips the global L2 norm of `grads` to `max_norm`; returns the pre-clip norm.
pub fn clip_grad_norm(
    grads: &mut BTreeMap<String, Vec<f32>>,
    max_norm: f64,
) -> Result<f64, String> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(format!(
            "std.optim.clip_grad_norm: max_norm must be positive, found {max_norm}"
        ));
    }
    let sq: f64 = grads
        .values()
        .flat_map(|v| v.iter())
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum();
    let norm = sq.sqrt();
    if norm > max_norm {
        let scale = (max_norm / norm) as f32;
        for v in grads.values_mut() {
            for x in v.iter_mut() {
                *x *= scale;
            }
        }
    }
    Ok(norm)
}

/// Runtime `std.optim.AdamW::new(lr, beta1?, beta2?, eps?, weight_decay?, loss_scale?, master_weights?)`.
pub(crate) fn adamw_new(args: &[Value]) -> Result<Value, RuntimeError> {
    let f = |i: usize, default: f64| -> Result<f64, RuntimeError> {
        match args.get(i) {
            None => Ok(default),
            Some(Value::Float(x)) => Ok(*x),
            Some(Value::Int(x)) => Ok(*x as f64),
            Some(v) => Err(RuntimeError::new(format!(
                "std.optim.AdamW::new: argument {} must be a Float, found {}",
                i + 1,
                v.type_name()
            ))),
        }
    };
    let opt = AdamW::new(
        f(0, 2e-4)?,
        f(1, 0.9)?,
        f(2, 0.95)?,
        f(3, 1e-8)?,
        f(4, 0.0)?,
        f(5, 1.0)?,
        match args.get(6) {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(v) => {
                return Err(RuntimeError::new(format!(
                    "std.optim.AdamW::new: master_weights must be a Bool, found {}",
                    v.type_name()
                )));
            }
        },
    )
    .map_err(RuntimeError::new)?;
    Ok(Value::Native(Native::Opt(Arc::new(
        std::sync::RwLock::new(opt),
    ))))
}

/// Runtime `std.optim.CosineSchedule::new(total_steps, min_lr?, warmup_steps?, base_lr?)`.
pub(crate) fn cosine_schedule_new(args: &[Value]) -> Result<Value, RuntimeError> {
    let int = |i: usize| -> Result<usize, RuntimeError> {
        match args.get(i) {
            Some(Value::Int(x)) if *x >= 0 => Ok(*x as usize),
            _ => Err(RuntimeError::new(format!(
                "std.optim.CosineSchedule::new: argument {} must be a non-negative Int",
                i + 1
            ))),
        }
    };
    let flt = |i: usize, default: f64| -> Result<f64, RuntimeError> {
        match args.get(i) {
            None => Ok(default),
            Some(Value::Float(x)) => Ok(*x),
            Some(Value::Int(x)) => Ok(*x as f64),
            Some(v) => Err(RuntimeError::new(format!(
                "std.optim.CosineSchedule::new: argument {} must be a Float, found {}",
                i + 1,
                v.type_name()
            ))),
        }
    };
    let s = CosineSchedule::new(int(0)?, flt(1, 0.0)?, int(2)?, flt(3, 2e-4)?)
        .map_err(RuntimeError::new)?;
    Ok(Value::Native(Native::Schedule(Arc::new(
        std::sync::RwLock::new(s),
    ))))
}

/// Runtime `std.optim.accumulate(n)`.
pub(crate) fn accumulate_new(args: &[Value]) -> Result<Value, RuntimeError> {
    let n = match args.first() {
        Some(Value::Int(x)) if *x > 0 => *x as usize,
        _ => {
            return Err(RuntimeError::new(
                "std.optim.accumulate: argument 1 must be a positive Int",
            ));
        }
    };
    Ok(Value::Native(Native::Accumulator(Arc::new(
        std::sync::RwLock::new(GradientAccumulator::new(n).map_err(RuntimeError::new)?),
    ))))
}

use crate::value::Native;

/// Compatibility dispatch for `std::optim::*` used by `std_impl::call_function`.
#[allow(dead_code)]
pub(crate) fn call(
    _interp: &crate::interp::Interp,
    path: &str,
    args: &crate::value::Args,
    _result: &telvax_hir::Ty,
) -> Result<Value, crate::RuntimeError> {
    match path {
        "std::optim::AdamW::new" => adamw_new(args),
        "std::optim::CosineSchedule::new" => cosine_schedule_new(args),
        "std::optim::accumulate" => accumulate_new(args),
        other => Err(crate::RuntimeError::new(format!(
            "std.optim has no function `{other}`"
        ))),
    }
}

pub(crate) fn method(
    receiver: &Value,
    name: &str,
    _args: &[Value],
) -> Result<Value, crate::RuntimeError> {
    match receiver {
        Value::Native(Native::Opt(o)) => match name {
            "step" => Ok(Value::Int(
                o.read().unwrap_or_else(|e| e.into_inner()).step as i64,
            )),
            other => Err(crate::RuntimeError::new(format!(
                "AdamW has no method `{other}`"
            ))),
        },
        Value::Native(Native::Schedule(sc)) => match name {
            "lr" => Ok(Value::Float(
                sc.read().unwrap_or_else(|e| e.into_inner()).lr(),
            )),
            "step" => Ok(Value::Int(
                sc.read().unwrap_or_else(|e| e.into_inner()).step as i64,
            )),
            other => Err(crate::RuntimeError::new(format!(
                "Schedule has no method `{other}`"
            ))),
        },
        _ => Err(crate::RuntimeError::new(format!(
            "{} has no method `{name}`",
            receiver.type_name()
        ))),
    }
}

/// Placeholder for the RFC 0051 step report (reserved native variant).
#[derive(Debug)]
pub struct StepReport;
