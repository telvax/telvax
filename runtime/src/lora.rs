//! LoRA adapters, PEFT-compatible adapter export, NF4 merging guards and CPU SFT training
//! (RFC 0053 §1 and §3, #628).
//!
//! Adapters add `scale * B @ A` to frozen base linear projections, where `A` is `[r, In]` and `B`
//! is `[Out, r]`. Base weights are never differentiated; the analytic backward pass produces
//! gradients only for `A` and `B`, so frozen base gradients are exactly zero.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

use serde_json::Value as Json;

use crate::RuntimeError;
use crate::accum::pairwise_dot_strided;
use crate::data::{Batch, masked_shifted_ce, tensor_i64};
use crate::optim::{AdamW, CosineSchedule, GradientAccumulator, clip_grad_norm};
use crate::safetensors_hf;
use crate::transformer::{self, CausalLM};
use crate::value::{GeneratorVal, HalfKind, Native, TensorVal, Value};

const LORA: &str = "std.lora";

pub const DEFAULT_TARGETS: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

#[derive(Debug, Clone)]
pub struct LoraOptions {
    pub r: usize,
    pub alpha: f64,
    pub dropout: f64,
    pub targets: Vec<String>,
    pub use_rslora: bool,
}

impl LoraOptions {
    pub fn new(
        r: usize,
        alpha: f64,
        dropout: f64,
        targets: Vec<String>,
        use_rslora: bool,
    ) -> Result<Self, String> {
        if r == 0 {
            return Err(format!(
                "{LORA}.Options::new: rank must be positive, found 0"
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!(
                "{LORA}.Options::new: alpha must be positive, found {alpha}"
            ));
        }
        if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
            return Err(format!(
                "{LORA}.Options::new: dropout must be in [0, 1), found {dropout}"
            ));
        }
        if targets.is_empty() {
            return Err(format!("{LORA}.Options::new: targets must not be empty"));
        }
        for t in &targets {
            if !DEFAULT_TARGETS.contains(&t.as_str()) {
                return Err(format!(
                    "{LORA}.Options::new: unknown target `{t}`; available: {}",
                    DEFAULT_TARGETS.join(", ")
                ));
            }
        }
        Ok(Self {
            r,
            alpha,
            dropout,
            targets,
            use_rslora,
        })
    }

    pub fn scale(&self) -> f64 {
        if self.use_rslora {
            self.alpha / (self.r as f64).sqrt()
        } else {
            self.alpha / self.r as f64
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdapterPair {
    pub a: Arc<TensorVal>,
    pub b: Arc<TensorVal>,
}

#[derive(Debug, Clone)]
pub struct LoRAModel {
    pub base: CausalLM,
    pub opts: LoraOptions,
    /// Keyed by HF projection name `model.layers.{l}.{proj}.weight`.
    pub adapters: BTreeMap<String, AdapterPair>,
    /// `true` disables LoRA dropout (`std.lora.set_eval`).
    pub eval: bool,
    pub merged: bool,
    /// Folded delta per HF projection name, retained for `unmerge`.
    pub merge_delta: BTreeMap<String, Arc<TensorVal>>,
    /// Seed of the dropout mask used during training.
    pub dropout_seed: i64,
}

impl LoRAModel {
    pub fn scale(&self) -> f64 {
        self.opts.scale()
    }

    /// PEFT key stem: `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`.
    pub fn peft_key(key: &str, which: &str) -> String {
        let stem = key.strip_suffix(".weight").unwrap_or(key);
        format!("base_model.model.{stem}.lora_{which}.weight")
    }

    /// `A` and `B` as f32 vectors of shape `[r, In]` and `[Out, r]`.
    fn pair_f32(&self, key: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
        let p = self
            .adapters
            .get(key)
            .ok_or_else(|| format!("{LORA}: no adapter for `{key}`"))?;
        Ok((p.a.to_f32_vec(), p.b.to_f32_vec()))
    }

    fn dropout_mask(&self, x: &[f32], seed: i64) -> Vec<f32> {
        if self.eval || self.opts.dropout == 0.0 {
            return x.to_vec();
        }
        let rng = GeneratorVal::new(seed);
        let keep = 1.0 - self.opts.dropout;
        let inv = 1.0 / keep;
        x.iter()
            .map(|v| {
                if rng.float() < keep {
                    *v * inv as f32
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Effective linear projection `x @ (W + scale * B @ A)^T` with optional LoRA dropout and
    /// optional recording of `mid = dropout(x) @ A^T` `[rows, r]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn effective_linear(
        &self,
        key: &str,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        record: Option<&mut BTreeMap<String, Vec<f32>>>,
        dropout_seed: i64,
    ) -> Result<Vec<f32>, RuntimeError> {
        let w = self.base.weight_f32(key).map_err(RuntimeError::new)?;
        let mut y = transformer::linear(x, &w, rows, in_dim, out_dim);
        if !self.merged
            && let Some(pair) = self.adapters.get(key)
        {
            let r = self.opts.r;
            let a = pair.a.to_f32_vec();
            let b = pair.b.to_f32_vec();
            let xd = self.dropout_mask(x, dropout_seed);
            let mut mid = vec![0.0_f32; rows * r];
            for row in 0..rows {
                for j in 0..r {
                    mid[row * r + j] =
                        pairwise_dot_strided(&xd, row * in_dim, 1, &a, j * in_dim, 1, in_dim);
                }
            }
            let scale = self.scale() as f32;
            for row in 0..rows {
                for j in 0..out_dim {
                    let delta = pairwise_dot_strided(&mid, row * r, 1, &b, j * r, 1, r);
                    y[row * out_dim + j] += scale * delta;
                }
            }
            if let Some(slot) = record {
                slot.insert(key.to_string(), mid);
            }
        }
        Ok(y)
    }

    /// Logits of the wrapped model for `input_ids` `[B, T]`, in `f32`.
    pub fn logits(&self, ids: &[i64], b: usize, t: usize) -> Result<TensorVal, RuntimeError> {
        let hook = |key: &str, x: &[f32], rows: usize, ind: usize, outd: usize| {
            self.effective_linear(key, x, rows, ind, outd, None, self.dropout_seed)
        };
        let out =
            transformer::forward_with_linear::<f32>(&self.base, ids, b, t, None, None, &hook)?;
        Ok(TensorVal::from_f32(
            vec![b, t, self.base.config.vocab_size],
            out.logits,
        ))
    }

    /// Adapter parameters in PEFT key order, as f32 tensors (for checkpoint / optimizer).
    pub fn adapter_tensors(&self) -> BTreeMap<String, Arc<TensorVal>> {
        let mut out = BTreeMap::new();
        for (key, p) in &self.adapters {
            out.insert(
                Self::peft_key(key, "A"),
                Arc::new(TensorVal::from_f32(p.a.shape.clone(), p.a.to_f32_vec())),
            );
            out.insert(
                Self::peft_key(key, "B"),
                Arc::new(TensorVal::from_f32(p.b.shape.clone(), p.b.to_f32_vec())),
            );
        }
        out
    }

    /// Restores A/B weights from a checkpoint's flat PEFT tensor map (used by `--resume`).
    pub fn load_adapter_tensors(
        &mut self,
        tensors: &BTreeMap<String, Arc<TensorVal>>,
    ) -> Result<(), String> {
        for (key, pair) in &mut self.adapters {
            let a_key = Self::peft_key(key, "A");
            let b_key = Self::peft_key(key, "B");
            let a = tensors.get(&a_key).ok_or_else(|| {
                format!("{LORA}.load_adapter_tensors: missing `{a_key}` in checkpoint")
            })?;
            let b = tensors.get(&b_key).ok_or_else(|| {
                format!("{LORA}.load_adapter_tensors: missing `{b_key}` in checkpoint")
            })?;
            if a.shape != pair.a.shape || b.shape != pair.b.shape {
                return Err(format!(
                    "{LORA}.load_adapter_tensors: shape mismatch for `{key}`"
                ));
            }
            pair.a = a.clone();
            pair.b = b.clone();
        }
        Ok(())
    }

    fn write_adapter_tensors(&self, dir: &Path) -> Result<(), String> {
        let map = self.adapter_tensors();
        safetensors_hf::write_safetensors(&dir.join("adapter_model.safetensors"), &map)?;
        let mut cfg: BTreeMap<String, Json> = BTreeMap::new();
        cfg.insert(
            "base_model_name_or_path".into(),
            Json::String(self.base.dir.clone().unwrap_or_else(|| "unknown".into())),
        );
        cfg.insert("bias".into(), Json::String("none".into()));
        cfg.insert("lora_alpha".into(), Json::from(self.opts.alpha));
        cfg.insert("lora_dropout".into(), Json::from(self.opts.dropout));
        cfg.insert("peft_version".into(), Json::String("0.15.2".into()));
        cfg.insert("r".into(), Json::from(self.opts.r));
        cfg.insert(
            "target_modules".into(),
            Json::Array(
                self.opts
                    .targets
                    .iter()
                    .map(|t| Json::String(t.clone()))
                    .collect(),
            ),
        );
        cfg.insert("task_type".into(), Json::String("CAUSAL_LM".into()));
        cfg.insert(
            "telvax_version".into(),
            Json::String(env!("CARGO_PKG_VERSION").into()),
        );
        cfg.insert("use_rslora".into(), Json::Bool(self.opts.use_rslora));
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&cfg).map_err(|e| format!("{LORA}.save_adapter: {e}"))?,
        )
        .map_err(|e| format!("{LORA}.save_adapter: cannot write adapter_config.json: {e}"))?;
        Ok(())
    }
}

/// `std.lora.wrap(model, opts, seed?)`.
pub fn wrap(base: CausalLM, opts: LoraOptions, seed: i64) -> Result<LoRAModel, String> {
    if !base.blocks.is_empty() {
        let mut available = Vec::new();
        for t in &DEFAULT_TARGETS {
            let key = format!("model.layers.0.{}.weight", suffix_of(t));
            if base.linear_weight(&key).is_ok() {
                available.push(t.to_string());
            }
        }
        for t in &opts.targets {
            if !available.contains(t) {
                return Err(format!(
                    "{LORA}.wrap: target `{t}` not found in model; available: {}",
                    available.join(", ")
                ));
            }
        }
    }
    let mut adapters = BTreeMap::new();
    for layer in 0..base.blocks.len() {
        for target in &opts.targets {
            let key = format!("model.layers.{layer}.{}.weight", suffix_of(target));
            let w = base.linear_weight(&key)?;
            let (out_dim, in_dim) = (w.shape[0], w.shape[1]);
            let salt = fnv1a(&LoRAModel::peft_key(&key, "A"));
            let rng = GeneratorVal::new(seed ^ salt);
            let bound = 1.0 / (in_dim as f64).sqrt();
            let a: Vec<f32> = (0..opts.r * in_dim)
                .map(|_| ((rng.float() * 2.0 - 1.0) * bound) as f32)
                .collect();
            let b = vec![0.0_f32; out_dim * opts.r];
            adapters.insert(
                key,
                AdapterPair {
                    a: Arc::new(TensorVal::from_f32(vec![opts.r, in_dim], a)),
                    b: Arc::new(TensorVal::from_f32(vec![out_dim, opts.r], b)),
                },
            );
        }
    }
    Ok(LoRAModel {
        base,
        opts,
        adapters,
        eval: true,
        merged: false,
        merge_delta: BTreeMap::new(),
        dropout_seed: seed,
    })
}

fn suffix_of(target: &str) -> String {
    if target.ends_with("_proj") {
        if ["q_proj", "k_proj", "v_proj", "o_proj"].contains(&target) {
            format!("self_attn.{target}")
        } else {
            format!("mlp.{target}")
        }
    } else {
        target.to_string()
    }
}

fn fnv1a(s: &str) -> i64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h as i64
}

fn round_f32(x: f32, like: &TensorVal) -> f32 {
    match like.half {
        Some(HalfKind::BF16) => half::bf16::from_f32(x).to_f32(),
        Some(HalfKind::F16) => half::f16::from_f32(x).to_f32(),
        None => x,
    }
}

fn round_like(x: f32, like: &TensorVal) -> f32 {
    match like.half {
        Some(HalfKind::BF16) => half::bf16::from_f32(x).to_f32(),
        Some(HalfKind::F16) => half::f16::from_f32(x).to_f32(),
        None => x,
    }
}

fn with_replaced_weight(base: &CausalLM, key: &str, w: Arc<TensorVal>) -> Result<CausalLM, String> {
    let mut out = base.clone();
    let (layer, suffix) = key
        .strip_prefix("model.layers.")
        .and_then(|r| r.split_once('.'))
        .ok_or_else(|| format!("{LORA}: unknown target key `{key}`"))?;
    let l: usize = layer
        .parse()
        .map_err(|_| format!("{LORA}: unknown target key `{key}`"))?;
    let b = out
        .blocks
        .get_mut(l)
        .ok_or_else(|| format!("{LORA}: unknown target key `{key}`"))?;
    let slot = match suffix {
        "self_attn.q_proj.weight" => &mut b.q,
        "self_attn.k_proj.weight" => &mut b.k,
        "self_attn.v_proj.weight" => &mut b.v,
        "self_attn.o_proj.weight" => &mut b.o,
        "mlp.gate_proj.weight" => &mut b.gate,
        "mlp.up_proj.weight" => &mut b.up,
        "mlp.down_proj.weight" => &mut b.down,
        _ => return Err(format!("{LORA}: unknown target key `{key}`")),
    };
    *slot = w;
    Ok(out)
}

/// Folds `W' = W + to_dtype(scale * B @ A, W.dtype)` into the base in place.
pub fn merge(model: &mut LoRAModel) -> Result<(), String> {
    if model.base.is_nf4() {
        return Err(format!(
            "{LORA}.merge: cannot merge an NF4-quantized base; dequantize first"
        ));
    }
    if model.merged {
        return Err(format!(
            "{LORA}.merge: cannot merge twice without {LORA}.unmerge"
        ));
    }
    let scale = model.scale() as f32;
    let mut base = model.base.clone();
    let mut deltas = BTreeMap::new();
    for (key, pair) in &model.adapters {
        let (shape, half, arrow_dtype) = {
            let w = base.linear_weight(key)?;
            (w.shape.clone(), w.half, w.dtype().clone())
        };
        let (out_dim, in_dim) = (shape[0], shape[1]);
        let w = TensorVal::from_f32(shape.clone(), base.linear_weight(key)?.to_f32_vec());
        let wv = w.to_f32_vec();
        let a = pair.a.to_f32_vec();
        let b = pair.b.to_f32_vec();
        let mut delta = vec![0.0_f32; wv.len()];
        for j in 0..out_dim {
            for i in 0..in_dim {
                let d = pairwise_dot_strided(&b, j * model.opts.r, 1, &a, i, in_dim, model.opts.r);
                delta[j * in_dim + i] = round_f32(scale * d, &w);
            }
        }
        let mut folded = Vec::with_capacity(wv.len());
        for (x, d) in wv.iter().zip(&delta) {
            folded.push(round_f32(*x + *d, &w));
        }
        let mut new_w = TensorVal::from_f32(shape.clone(), folded);
        new_w = match half {
            Some(HalfKind::BF16) => TensorVal::from_bf16(shape.clone(), new_w.to_f32_vec()),
            Some(HalfKind::F16) => TensorVal::from_f16(shape.clone(), new_w.to_f32_vec()),
            None => match arrow_dtype {
                arrow::datatypes::DataType::Float64 => {
                    TensorVal::from_f64(shape.clone(), new_w.to_f64_vec())
                }
                _ => new_w,
            },
        };
        base = with_replaced_weight(&base, key, Arc::new(new_w))?;
        deltas.insert(key.clone(), Arc::new(TensorVal::from_f32(shape, delta)));
    }
    model.base = base;
    model.merge_delta = deltas;
    model.merged = true;
    Ok(())
}

/// Subtracts the same folded delta, restoring base weights.
pub fn unmerge(model: &mut LoRAModel) -> Result<(), String> {
    if model.base.is_nf4() {
        return Err(format!(
            "{LORA}.unmerge: cannot unmerge an NF4-quantized base; dequantize first"
        ));
    }
    if !model.merged {
        return Err(format!("{LORA}.unmerge: model is not merged"));
    }
    let mut base = model.base.clone();
    for (key, delta_t) in &model.merge_delta {
        let w = base.linear_weight(key)?;
        let wv = w.to_f32_vec();
        let d = delta_t.to_f32_vec();
        let restored: Vec<f32> = wv
            .iter()
            .zip(&d)
            .map(|(x, d)| round_like(*x - *d, w))
            .collect();
        let new_w = match w.half {
            Some(HalfKind::BF16) => TensorVal::from_bf16(w.shape.clone(), restored),
            Some(HalfKind::F16) => TensorVal::from_f16(w.shape.clone(), restored),
            None => match w.dtype() {
                &arrow::datatypes::DataType::Float64 => TensorVal::from_f64(
                    w.shape.clone(),
                    restored.into_iter().map(f64::from).collect(),
                ),
                _ => TensorVal::from_f32(w.shape.clone(), restored),
            },
        };
        base = with_replaced_weight(&base, key, Arc::new(new_w))?;
    }
    model.base = base;
    model.merge_delta.clear();
    model.merged = false;
    Ok(())
}

pub fn merged_model(model: &LoRAModel) -> Result<CausalLM, String> {
    if model.merged {
        return Ok(model.base.clone());
    }
    let mut copy = model.clone();
    merge(&mut copy)?;
    Ok(copy.base)
}

pub fn save_adapter(model: &LoRAModel, dir: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("{LORA}.save_adapter: cannot create `{dir}`: {e}"))?;
    model.write_adapter_tensors(Path::new(dir))
}

pub fn load_adapter(model: &mut LoRAModel, dir: &str) -> Result<(), String> {
    let cfg_path = Path::new(dir).join("adapter_config.json");
    let text = std::fs::read_to_string(&cfg_path).map_err(|e| {
        format!(
            "{LORA}.load_adapter: cannot read `{}`: {e}",
            cfg_path.display()
        )
    })?;
    let cfg: Json = serde_json::from_str(&text)
        .map_err(|e| format!("{LORA}.load_adapter: invalid adapter_config.json: {e}"))?;
    let rank = cfg.get("r").and_then(Json::as_u64).unwrap_or(0) as usize;
    if rank != model.opts.r {
        return Err(format!(
            "{LORA}.load_adapter: adapter_config.json rank {rank} does not match Options rank {}",
            model.opts.r
        ));
    }
    if let Some(targets) = cfg.get("target_modules").and_then(Json::as_array) {
        for t in targets {
            let Some(t) = t.as_str() else { continue };
            if !DEFAULT_TARGETS.contains(&t) {
                return Err(format!(
                    "{LORA}.load_adapter: adapter_config.json lists target `{t}` which is not supported"
                ));
            }
            let key = format!("model.layers.0.{}.weight", suffix_of(t));
            if model.base.linear_weight(&key).is_err() {
                return Err(format!(
                    "{LORA}.load_adapter: adapter_config.json lists target `{t}` which is absent from this model"
                ));
            }
        }
    }
    let tensors = safetensors_hf::load_safetensors(
        &Path::new(dir)
            .join("adapter_model.safetensors")
            .to_string_lossy(),
    )?;
    let mut loaded: BTreeMap<String, AdapterPair> = BTreeMap::new();
    for (key, a_t) in &tensors {
        let Some((stem, which)) = key
            .strip_prefix("base_model.model.")
            .and_then(|k| k.strip_suffix(".lora_A.weight").map(|s| (s, "A")))
            .or_else(|| {
                key.strip_prefix("base_model.model.")
                    .and_then(|k| k.strip_suffix(".lora_B.weight").map(|s| (s, "B")))
            })
        else {
            continue;
        };
        let full = format!("{stem}.weight");
        if model.base.linear_weight(&full).is_err() {
            return Err(format!(
                "{LORA}.load_adapter: adapter tensor `{key}` is absent from this model"
            ));
        }
        let entry = loaded.entry(full).or_insert_with(|| {
            let shape_a = model
                .adapters
                .values()
                .next()
                .map(|p| p.a.shape.len())
                .unwrap_or(2);
            let _ = shape_a;
            AdapterPair {
                a: Arc::new(TensorVal::from_f32(vec![1], vec![0.0])),
                b: Arc::new(TensorVal::from_f32(vec![1], vec![0.0])),
            }
        });
        let t = Arc::new(TensorVal::from_f32(a_t.shape.clone(), a_t.to_f32_vec()));
        if which == "A" {
            entry.a = t;
        } else {
            entry.b = t;
        }
    }
    if loaded.is_empty() {
        return Err(format!(
            "{LORA}.load_adapter: no PEFT adapter tensors found in `{dir}`"
        ));
    }
    if model.merged {
        unmerge(model)?;
    }
    model.adapters = loaded;
    Ok(())
}

pub fn save_merged(model: &LoRAModel, dir: &str) -> Result<(), String> {
    let merged = merged_model(model)?;
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("{LORA}.save_merged: cannot create `{dir}`: {e}"))?;
    safetensors_hf::write_safetensors(
        &Path::new(dir).join("model.safetensors"),
        &merged.params_map(),
    )?;
    let cfg_text = match &merged.dir {
        Some(d) => std::fs::read_to_string(Path::new(d).join("config.json"))
            .map_err(|e| format!("{LORA}.save_merged: cannot read config.json: {e}"))?,
        None => merged.config.to_hf_json(),
    };
    std::fs::write(Path::new(dir).join("config.json"), cfg_text)
        .map_err(|e| format!("{LORA}.save_merged: cannot write config.json: {e}"))?;
    if let Some(d) = &merged.dir {
        for name in ["tokenizer.json", "tokenizer.model"] {
            let src = Path::new(d).join(name);
            if src.exists() {
                std::fs::copy(&src, Path::new(dir).join(name))
                    .map_err(|e| format!("{LORA}.save_merged: cannot copy {name}: {e}"))?;
            }
        }
    }
    Ok(())
}

// ---- CPU training forward/backward (f32 accumulation) ----

struct LayerTrace {
    hn: Vec<f32>,
    u1: Vec<f32>,
    rms1: Vec<f32>,
    q: Vec<f32>,
    k_new: Vec<f32>,
    probs: Vec<f32>,
    attn: Vec<f32>,
    h2: Vec<f32>,
    u2: Vec<f32>,
    rms2: Vec<f32>,
    g: Vec<f32>,
    u: Vec<f32>,
    act: Vec<f32>,
    mids: BTreeMap<String, Vec<f32>>,
}

struct Trace {
    b: usize,
    t: usize,
    s: usize,
    u_final: Vec<f32>,
    rms_final: Vec<f32>,
    layers: Vec<LayerTrace>,
}

fn rms_forward(x: &[f32], w: &[f32], c: usize, eps: f64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut u = Vec::with_capacity(x.len());
    let mut rms = Vec::with_capacity(x.len() / c);
    let mut hn = Vec::with_capacity(x.len());
    for row in x.chunks_exact(c) {
        let mean_sq =
            crate::accum::pairwise_sum_by(c, |j| f64::from(row[j]) * f64::from(row[j])) / c as f64;
        let r = (mean_sq + eps).sqrt() as f32;
        rms.push(r);
        for j in 0..c {
            let v = row[j] / r;
            u.push(v);
            hn.push(v * w[j]);
        }
    }
    (hn, u, rms)
}

fn rms_backward(u: &[f32], rms: &[f32], dy: &[f32], w: &[f32], c: usize) -> Vec<f32> {
    let mut dx = vec![0.0_f32; dy.len()];
    for (row_i, (row_u, row_dy)) in u.chunks_exact(c).zip(dy.chunks_exact(c)).enumerate() {
        let r = rms[row_i];
        let du: Vec<f32> = row_dy.iter().zip(w).map(|(d, w)| *d * *w).collect();
        let dot: f64 =
            crate::accum::pairwise_sum_by(c, |j| f64::from(du[j]) * f64::from(row_u[j])) / c as f64;
        for j in 0..c {
            dx[row_i * c + j] = (du[j] - row_u[j] * dot as f32) / r;
        }
    }
    dx
}

fn rope_backward(
    dy: &mut [f32],
    b: usize,
    t_len: usize,
    h: usize,
    d: usize,
    start: usize,
    inv_freq: &[f64],
) {
    let half = d / 2;
    for bi in 0..b {
        for t in 0..t_len {
            let pos = (start + t) as f64;
            for j in 0..half {
                let freq = (pos * inv_freq[j]) as f32;
                let (c, s) = (freq.cos(), freq.sin());
                for head in 0..h {
                    let base = bi * t_len * h * d + (t * h + head) * d;
                    let dy1 = dy[base + j];
                    let dy2 = dy[base + j + half];
                    dy[base + j] = dy1 * c + dy2 * s;
                    dy[base + j + half] = dy2 * c - dy1 * s;
                }
            }
        }
    }
}

#[derive(Debug, Default)]
struct AdapterGrads {
    da: Vec<f32>,
    db: Vec<f32>,
}

/// Adds `dA = dmid^T @ x` `[r, in]` and `dB = dy^T @ mid` `[out, r]` for one LoRA projection.
#[allow(clippy::too_many_arguments)]
fn accumulate_lora_grads(
    out: &mut BTreeMap<String, AdapterGrads>,
    key: &str,
    x: &[f32],
    dy: &[f32],
    mid: &[f32],
    b_mat: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    r: usize,
    scale: f32,
) {
    if b_mat.is_empty() || mid.is_empty() {
        return;
    }
    let entry = out.entry(key.to_string()).or_insert_with(|| AdapterGrads {
        da: vec![0.0; r * in_dim],
        db: vec![0.0; out_dim * r],
    });
    // dmid = dy @ (scale * B) [rows, r]
    for row in 0..rows {
        for j in 0..r {
            let dmid = scale * pairwise_dot_strided(dy, row * out_dim, 1, b_mat, j, r, out_dim);
            for i in 0..in_dim {
                entry.da[j * in_dim + i] += dmid * x[row * in_dim + i];
            }
        }
    }
    for o in 0..out_dim {
        for j in 0..r {
            let mut acc = 0.0_f32;
            for row in 0..rows {
                acc += dy[row * out_dim + o] * mid[row * r + j];
            }
            entry.db[o * r + j] += acc;
        }
    }
}

impl LoRAModel {
    /// Training forward + analytic backward through the frozen Transformer, returning the mean
    /// shifted CE loss and gradients keyed by PEFT `lora_A` / `lora_B` names.
    pub fn sft_forward_backward(
        &self,
        batch: &Batch,
        dropout_seed: i64,
    ) -> Result<(f64, BTreeMap<String, Vec<f32>>), RuntimeError> {
        let c = &self.base.config;
        let (c_dim, h, hkv, d, i_dim, v) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.intermediate_size,
            c.vocab_size,
        );
        let ids = tensor_i64(&batch.input_ids)?;
        let labels = tensor_i64(&batch.labels)?;
        let b = batch.input_ids.shape[0];
        let t = batch.input_ids.shape[1];
        let rows = b * t;
        if b == 0 || t == 0 {
            return err(format!("{LORA}.sft_loss: empty batch"));
        }
        if ids.len() != rows || labels.len() != rows {
            return err(format!("{LORA}.sft_loss: input_ids/labels shape mismatch"));
        }
        for &id in &ids {
            if id < 0 || id as usize >= v {
                return err(format!("{LORA}.sft_loss: input id {id} outside vocab {v}"));
            }
        }
        let inv_freq = c.inv_freq();
        let scale_attn = 1.0 / (d as f64).sqrt();
        let embed = self.base.embed.to_f32_vec();
        let mut x = Vec::with_capacity(rows * c_dim);
        for &id in &ids {
            x.extend_from_slice(&embed[id as usize * c_dim..(id as usize + 1) * c_dim]);
        }
        let mut causal = vec![false; t * t];
        for ti in 0..t {
            for s in 0..t {
                causal[ti * t + s] = s > ti;
            }
        }
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (layer, blk) in self.base.blocks.iter().enumerate() {
            let pre = format!("model.layers.{layer}");
            let (hn, u1, rms1) =
                rms_forward(&x, &blk.input_norm.to_f32_vec(), c_dim, c.rms_norm_eps);
            let mut mids = BTreeMap::new();
            let mut q = self.effective_linear(
                &format!("{pre}.self_attn.q_proj.weight"),
                &hn,
                rows,
                c_dim,
                h * d,
                Some(&mut mids),
                dropout_seed,
            )?;
            let mut k_new = self.effective_linear(
                &format!("{pre}.self_attn.k_proj.weight"),
                &hn,
                rows,
                c_dim,
                hkv * d,
                Some(&mut mids),
                dropout_seed,
            )?;
            let v_new = self.effective_linear(
                &format!("{pre}.self_attn.v_proj.weight"),
                &hn,
                rows,
                c_dim,
                hkv * d,
                Some(&mut mids),
                dropout_seed,
            )?;
            for bi in 0..b {
                transformer::apply_rope(&mut q, bi, t, h, d, 0, &inv_freq);
                transformer::apply_rope(&mut k_new, bi, t, hkv, d, 0, &inv_freq);
            }
            let mut probs = vec![0.0_f32; b * h * t * t];
            let mut attn = vec![0.0_f32; rows * h * d];
            for bi in 0..b {
                for head in 0..h {
                    for ti in 0..t {
                        let q_row = (bi * t + ti) * (h * d) + head * d;
                        let kv_head = head / (h / hkv);
                        let mut scores = Vec::with_capacity(t);
                        for s in 0..t {
                            let k_row = (bi * t + s) * (hkv * d) + kv_head * d;
                            let dot = pairwise_dot_strided(&q, q_row, 1, &k_new, k_row, 1, d);
                            scores.push(if causal[ti * t + s] {
                                -1e9
                            } else {
                                dot * scale_attn as f32
                            });
                        }
                        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let ex: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                        let sum = crate::accum::pairwise_sum_by(t, |s| f64::from(ex[s])) as f32;
                        let pr: Vec<f32> = ex.iter().map(|s| *s / sum).collect();
                        let base = ((bi * h + head) * t + ti) * t;
                        probs[base..base + t].copy_from_slice(&pr);
                        for j in 0..d {
                            let out_idx = q_row + j;
                            attn[out_idx] = crate::accum::pairwise_sum_by(t, |s| {
                                f64::from(pr[s])
                                    * f64::from(v_new[(bi * t + s) * (hkv * d) + kv_head * d + j])
                            }) as f32;
                        }
                    }
                }
            }
            let attn_out = self.effective_linear(
                &format!("{pre}.self_attn.o_proj.weight"),
                &attn,
                rows,
                h * d,
                c_dim,
                Some(&mut mids),
                dropout_seed,
            )?;
            for (a, o) in x.iter_mut().zip(&attn_out) {
                *a += *o;
            }
            let (h2, u2, rms2) =
                rms_forward(&x, &blk.post_norm.to_f32_vec(), c_dim, c.rms_norm_eps);
            let g = self.effective_linear(
                &format!("{pre}.mlp.gate_proj.weight"),
                &h2,
                rows,
                c_dim,
                i_dim,
                Some(&mut mids),
                dropout_seed,
            )?;
            let u = self.effective_linear(
                &format!("{pre}.mlp.up_proj.weight"),
                &h2,
                rows,
                c_dim,
                i_dim,
                Some(&mut mids),
                dropout_seed,
            )?;
            let act = transformer::silu_mul(&g, &u);
            let ffn = self.effective_linear(
                &format!("{pre}.mlp.down_proj.weight"),
                &act,
                rows,
                i_dim,
                c_dim,
                Some(&mut mids),
                dropout_seed,
            )?;
            for (a, f) in x.iter_mut().zip(&ffn) {
                *a += *f;
            }
            layers.push(LayerTrace {
                hn,
                u1,
                rms1,
                q,
                k_new,
                probs,
                attn,
                h2,
                u2,
                rms2,
                g,
                u,
                act,
                mids,
            });
        }
        let (hn_final, u_final, rms_final) =
            rms_forward(&x, &self.base.norm.to_f32_vec(), c_dim, c.rms_norm_eps);
        let head_w = self.base.head.to_f32_vec();
        let mut logits = transformer::linear(&hn_final, &head_w, rows, c_dim, v);
        for (lv, chunk) in logits.chunks_exact_mut(v).enumerate() {
            for x in chunk.iter_mut() {
                if !x.is_finite() {
                    return err(format!("{LORA}.sft_loss: non-finite logits at row {lv}"));
                }
            }
        }
        let (loss, dlogits) = masked_shifted_ce(&logits, &labels, b, t, v);
        if !loss.is_finite() {
            return err(format!("{LORA}.sft_loss: no supervised tokens in batch"));
        }
        let trace = Trace {
            b,
            t,
            s: t,
            u_final,
            rms_final,
            layers,
        };
        let grads = self.backward(&trace, &dlogits, &head_w)?;
        Ok((loss, grads))
    }

    fn backward(
        &self,
        trace: &Trace,
        dlogits: &[f32],
        head_w: &[f32],
    ) -> Result<BTreeMap<String, Vec<f32>>, RuntimeError> {
        let c = &self.base.config;
        let (c_dim, h, hkv, d, i_dim, v) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.intermediate_size,
            c.vocab_size,
        );
        let rows = trace.b * trace.t;
        let scale = self.scale() as f32;
        let mut grads: BTreeMap<String, AdapterGrads> = BTreeMap::new();
        let mut dx = vec![0.0_f32; rows * c_dim];
        for row in 0..rows {
            for j in 0..c_dim {
                dx[row * c_dim + j] =
                    pairwise_dot_strided(dlogits, row * v, 1, head_w, j, c_dim, v);
            }
        }
        dx = rms_backward(
            &trace.u_final,
            &trace.rms_final,
            &dx,
            &self.base.norm.to_f32_vec(),
            c_dim,
        );
        let inv_freq = c.inv_freq();
        let scale_attn = 1.0 / (d as f64).sqrt() as f32;

        for (li, lt) in trace.layers.iter().enumerate().rev() {
            let pre = format!("model.layers.{li}");
            let blk = &self.base.blocks[li];
            let w_down = self
                .base
                .weight_f32(&format!("{pre}.mlp.down_proj.weight"))
                .map_err(RuntimeError::new)?;
            let w_gate = self
                .base
                .weight_f32(&format!("{pre}.mlp.gate_proj.weight"))
                .map_err(RuntimeError::new)?;
            let w_up = self
                .base
                .weight_f32(&format!("{pre}.mlp.up_proj.weight"))
                .map_err(RuntimeError::new)?;
            let w_o = self
                .base
                .weight_f32(&format!("{pre}.self_attn.o_proj.weight"))
                .map_err(RuntimeError::new)?;
            let w_q = self
                .base
                .weight_f32(&format!("{pre}.self_attn.q_proj.weight"))
                .map_err(RuntimeError::new)?;
            let w_k = self
                .base
                .weight_f32(&format!("{pre}.self_attn.k_proj.weight"))
                .map_err(RuntimeError::new)?;
            let w_v = self
                .base
                .weight_f32(&format!("{pre}.self_attn.v_proj.weight"))
                .map_err(RuntimeError::new)?;
            let r = self.opts.r;
            let pair_b = |key: &str| -> Result<Vec<f32>, RuntimeError> {
                if self.adapters.contains_key(key) {
                    self.pair_f32(key)
                        .map(|(_, b)| b)
                        .map_err(RuntimeError::new)
                } else {
                    Ok(Vec::new())
                }
            };
            let mid =
                |key: &str| -> &[f32] { lt.mids.get(key).map(|v| v.as_slice()).unwrap_or(&[]) };

            // FFN down_proj backward
            let d_ffn = dx.clone();
            let mut dact = vec![0.0_f32; rows * i_dim];
            for row in 0..rows {
                for j in 0..i_dim {
                    dact[row * i_dim + j] =
                        pairwise_dot_strided(&d_ffn, row * c_dim, 1, &w_down, j, i_dim, c_dim);
                }
            }
            let key_down = format!("{pre}.mlp.down_proj.weight");
            accumulate_lora_grads(
                &mut grads,
                &key_down,
                &lt.act,
                &d_ffn,
                mid(&key_down),
                &pair_b(&key_down)?,
                rows,
                i_dim,
                c_dim,
                r,
                scale,
            );

            let mut dg = vec![0.0_f32; rows * i_dim];
            let mut du = vec![0.0_f32; rows * i_dim];
            for i in 0..rows * i_dim {
                let gv = lt.g[i];
                let sig = if gv >= 0.0 {
                    1.0 / (1.0 + (-gv).exp())
                } else {
                    gv.exp() / (1.0 + gv.exp())
                };
                let silu_g = gv * sig;
                let dsilu = sig * (1.0 + gv * (1.0 - sig));
                dg[i] = dact[i] * lt.u[i] * dsilu;
                du[i] = dact[i] * silu_g;
            }
            let mut dh2 = vec![0.0_f32; rows * c_dim];
            for row in 0..rows {
                for j in 0..c_dim {
                    dh2[row * c_dim + j] =
                        pairwise_dot_strided(&dg, row * i_dim, 1, &w_gate, j, c_dim, i_dim)
                            + pairwise_dot_strided(&du, row * i_dim, 1, &w_up, j, c_dim, i_dim);
                }
            }
            let key_gate = format!("{pre}.mlp.gate_proj.weight");
            let key_up = format!("{pre}.mlp.up_proj.weight");
            accumulate_lora_grads(
                &mut grads,
                &key_gate,
                &lt.h2,
                &dg,
                mid(&key_gate),
                &pair_b(&key_gate)?,
                rows,
                c_dim,
                i_dim,
                r,
                scale,
            );
            accumulate_lora_grads(
                &mut grads,
                &key_up,
                &lt.h2,
                &du,
                mid(&key_up),
                &pair_b(&key_up)?,
                rows,
                c_dim,
                i_dim,
                r,
                scale,
            );
            let dx_norm2 = rms_backward(&lt.u2, &lt.rms2, &dh2, &blk.post_norm.to_f32_vec(), c_dim);
            let mut dx_attn = vec![0.0_f32; rows * c_dim];
            for i in 0..dx.len() {
                dx_attn[i] = d_ffn[i] + dx_norm2[i];
            }

            // Attention output projection backward
            let hd = h * d;
            let mut dattn = vec![0.0_f32; rows * hd];
            for row in 0..rows {
                for j in 0..hd {
                    dattn[row * hd + j] =
                        pairwise_dot_strided(&dx_attn, row * c_dim, 1, &w_o, j, c_dim, hd);
                }
            }
            let key_o = format!("{pre}.self_attn.o_proj.weight");
            accumulate_lora_grads(
                &mut grads,
                &key_o,
                &lt.attn,
                &dattn,
                mid(&key_o),
                &pair_b(&key_o)?,
                rows,
                hd,
                c_dim,
                r,
                scale,
            );

            // Attention backward
            let (b, t, s) = (trace.b, trace.t, trace.s);
            let mut dprobs = vec![0.0_f32; b * h * t * s];
            let mut dv_all = vec![0.0_f32; b * s * hkv * d];
            let mut dk_all = vec![0.0_f32; b * s * hkv * d];
            let mut dq = lt.q.clone();
            for bi in 0..b {
                for head in 0..h {
                    let kv_head = head / (h / hkv);
                    for ti in 0..t {
                        let q_row = (bi * t + ti) * hd + head * d;
                        let pbase = ((bi * h + head) * t + ti) * s;
                        let mut dot = 0.0_f32;
                        for si in 0..s {
                            let k_row = (bi * s + si) * (hkv * d) + kv_head * d;
                            let mut dp = 0.0_f32;
                            for j in 0..d {
                                dp += dattn[q_row + j] * lt.k_new[k_row + j];
                            }
                            dprobs[pbase + si] = dp;
                            dot += lt.probs[pbase + si] * dp;
                        }
                        for si in 0..s {
                            let pr = lt.probs[pbase + si];
                            let ds = pr * (dprobs[pbase + si] - dot);
                            let k_row = (bi * s + si) * (hkv * d) + kv_head * d;
                            for j in 0..d {
                                dq[q_row + j] += scale_attn * ds * lt.k_new[k_row + j];
                                dk_all[k_row + j] += scale_attn * ds * lt.q[q_row + j];
                                dv_all[k_row + j] += pr * dattn[q_row + j];
                            }
                        }
                    }
                }
            }
            let mut dk_new = vec![0.0_f32; rows * hkv * d];
            let mut dv_new = vec![0.0_f32; rows * hkv * d];
            for bi in 0..b {
                for si in 0..s {
                    for kv in 0..hkv {
                        let src = (bi * s + si) * (hkv * d) + kv * d;
                        let dst = (bi * t + si) * (hkv * d) + kv * d;
                        dk_new[dst..dst + d].copy_from_slice(&dk_all[src..src + d]);
                        dv_new[dst..dst + d].copy_from_slice(&dv_all[src..src + d]);
                    }
                }
            }
            rope_backward(&mut dq, b, t, h, d, 0, &inv_freq);
            rope_backward(&mut dk_new, b, t, hkv, d, 0, &inv_freq);
            let mut dhn = vec![0.0_f32; rows * c_dim];
            for row in 0..rows {
                for j in 0..c_dim {
                    dhn[row * c_dim + j] =
                        pairwise_dot_strided(&dq, row * hd, 1, &w_q, j, c_dim, hd)
                            + pairwise_dot_strided(
                                &dk_new,
                                row * hkv * d,
                                1,
                                &w_k,
                                j,
                                c_dim,
                                hkv * d,
                            )
                            + pairwise_dot_strided(
                                &dv_new,
                                row * hkv * d,
                                1,
                                &w_v,
                                j,
                                c_dim,
                                hkv * d,
                            );
                }
            }
            let key_q = format!("{pre}.self_attn.q_proj.weight");
            let key_k = format!("{pre}.self_attn.k_proj.weight");
            let key_v = format!("{pre}.self_attn.v_proj.weight");
            accumulate_lora_grads(
                &mut grads,
                &key_q,
                &lt.hn,
                &dq,
                mid(&key_q),
                &pair_b(&key_q)?,
                rows,
                c_dim,
                hd,
                r,
                scale,
            );
            accumulate_lora_grads(
                &mut grads,
                &key_k,
                &lt.hn,
                &dk_new,
                mid(&key_k),
                &pair_b(&key_k)?,
                rows,
                c_dim,
                hkv * d,
                r,
                scale,
            );
            accumulate_lora_grads(
                &mut grads,
                &key_v,
                &lt.hn,
                &dv_new,
                mid(&key_v),
                &pair_b(&key_v)?,
                rows,
                c_dim,
                hkv * d,
                r,
                scale,
            );
            let dx_norm1 =
                rms_backward(&lt.u1, &lt.rms1, &dhn, &blk.input_norm.to_f32_vec(), c_dim);
            // x = x_in + attn_out, so d(x_in) = d(x_attn) + d(x_norm1)
            dx = dx_attn;
            for i in 0..dx.len() {
                dx[i] += dx_norm1[i];
            }
        }
        let mut out = BTreeMap::new();
        for (key, g) in grads {
            out.insert(LoRAModel::peft_key(&key, "A"), g.da);
            out.insert(LoRAModel::peft_key(&key, "B"), g.db);
        }
        Ok(out)
    }
}

/// `std.lora.sft_loss(model, batch) -> Tensor[f32, 1]` (mean shifted CE with `-100` ignored).
pub fn sft_loss(model: &LoRAModel, batch: &Batch) -> Result<TensorVal, RuntimeError> {
    let (loss, _) = model.sft_forward_backward(batch, model.dropout_seed)?;
    Ok(TensorVal::from_f32(vec![1], vec![loss as f32]))
}

/// Trainer: holds FP32 optimizer slots, LR schedule, gradient accumulation and RNG state so a
/// CPU or GPU training loop is a single native call and can be checkpointed (RFC 0053/0054).
#[derive(Debug)]
pub struct LoraTrainer {
    pub opt: AdamW,
    pub schedule: Option<CosineSchedule>,
    pub accumulator: GradientAccumulator,
    pub step: i64,
    pub rng: GeneratorVal,
}

impl LoraTrainer {
    pub fn new(
        opt: AdamW,
        schedule: Option<CosineSchedule>,
        accum: usize,
        seed: i64,
    ) -> Result<Self, String> {
        Ok(Self {
            opt,
            schedule,
            accumulator: GradientAccumulator::new(accum)?,
            step: 0,
            rng: GeneratorVal::new(seed),
        })
    }

    /// One micro-batch: computes loss + A/B grads, accumulates, and steps when ready.
    /// Returns `Some(loss)` on an optimizer step.
    pub fn micro_batch(
        &mut self,
        model: &mut LoRAModel,
        batch: &Batch,
        max_grad_norm: f64,
    ) -> Result<Option<f64>, RuntimeError> {
        let seed = self.rng.next_u64() as i64;
        model.dropout_seed = seed;
        model.eval = false;
        let (loss, mut grads) = model.sft_forward_backward(batch, seed)?;
        clip_grad_norm(&mut grads, max_grad_norm).map_err(RuntimeError::new)?;
        self.accumulator.add(&grads);
        if !self.accumulator.ready() {
            return Ok(None);
        }
        let grads = self.accumulator.take();
        let lr = self
            .schedule
            .as_ref()
            .map(|s| s.lr_at(self.step.max(0) as usize))
            .unwrap_or(self.opt.lr);
        let mut params = model.adapter_tensors();
        self.opt
            .step(&mut params, &grads, lr)
            .map_err(RuntimeError::new)?;
        for (key, p) in model.adapters.iter_mut() {
            let a_key = LoRAModel::peft_key(key, "A");
            let b_key = LoRAModel::peft_key(key, "B");
            p.a = Arc::clone(&params[&a_key]);
            p.b = Arc::clone(&params[&b_key]);
        }
        self.step += 1;
        if let Some(s) = &mut self.schedule {
            s.step = self.step.max(0) as usize;
        }
        Ok(Some(loss))
    }
}

// ---- std bindings ----

pub(crate) fn options_new(args: &[Value]) -> Result<Value, RuntimeError> {
    let int = |i: usize, default: usize| -> Result<usize, RuntimeError> {
        match args.get(i) {
            None => Ok(default),
            Some(Value::Int(x)) if *x >= 0 => Ok(*x as usize),
            _ => err(format!(
                "{LORA}.Options::new: argument {} must be a non-negative Int",
                i + 1
            )),
        }
    };
    let flt = |i: usize, default: f64| -> Result<f64, RuntimeError> {
        match args.get(i) {
            None => Ok(default),
            Some(Value::Float(x)) => Ok(*x),
            Some(Value::Int(x)) => Ok(*x as f64),
            _ => err(format!(
                "{LORA}.Options::new: argument {} must be a Float",
                i + 1
            )),
        }
    };
    let targets = match args.get(3) {
        None => DEFAULT_TARGETS.iter().map(|s| s.to_string()).collect(),
        Some(Value::Vec(v)) => v
            .snapshot()
            .iter()
            .map(|x| match x {
                Value::Str(s) => Ok(s.to_string()),
                _ => err(format!("{LORA}.Options::new: targets must be a List[Text]")),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(other) => {
            return err(format!(
                "{LORA}.Options::new: targets must be a List[Text], found {}",
                other.type_name()
            ));
        }
    };
    let use_rslora = match args.get(4) {
        None => false,
        Some(Value::Bool(b)) => *b,
        _ => return err(format!("{LORA}.Options::new: use_rslora must be a Bool")),
    };
    let opts = LoraOptions::new(int(0, 0)?, flt(1, 16.0)?, flt(2, 0.0)?, targets, use_rslora)
        .map_err(RuntimeError::new)?;
    Ok(Value::Native(Native::LoraOptions(Arc::new(opts))))
}

pub(crate) fn want_options(v: &Value) -> Result<Arc<LoraOptions>, RuntimeError> {
    match v {
        Value::Native(Native::LoraOptions(o)) => Ok(Arc::clone(o)),
        _ => err(format!("{LORA}: expected Options, found {}", v.type_name())),
    }
}

pub(crate) fn want_lora(v: &Value) -> Result<Arc<RwLock<LoRAModel>>, RuntimeError> {
    match v {
        Value::Native(Native::LoRAModel(m)) => Ok(Arc::clone(m)),
        _ => err(format!(
            "{LORA}: expected LoRAModel, found {}",
            v.type_name()
        )),
    }
}

pub(crate) fn want_batch(v: &Value) -> Result<Arc<Batch>, RuntimeError> {
    match v {
        Value::Native(Native::Batch(b)) => Ok(Arc::clone(b)),
        _ => err(format!("{LORA}: expected Batch, found {}", v.type_name())),
    }
}

pub(crate) fn wrap_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(2..=3).contains(&args.len()) {
        return err(format!(
            "{LORA}.wrap: expected 2 to 3 arguments, found {}",
            args.len()
        ));
    }
    let Value::Native(Native::CausalLM(m)) = &args[0] else {
        return err(format!(
            "{LORA}.wrap: expected CausalLM, found {}",
            args[0].type_name()
        ));
    };
    let opts = want_options(&args[1])?;
    let seed = match args.get(2) {
        None => 0,
        Some(Value::Int(i)) => *i,
        _ => return err(format!("{LORA}.wrap: seed must be an Int")),
    };
    wrap((**m).clone(), (*opts).clone(), seed)
        .map(|m| Value::Native(Native::LoRAModel(Arc::new(RwLock::new(m)))))
        .map_err(RuntimeError::new)
}

pub(crate) fn params_value(args: &[Value]) -> Result<Value, RuntimeError> {
    let m = want_lora(
        args.first()
            .ok_or_else(|| RuntimeError::new(format!("{LORA}.params: missing model")))?,
    )?;
    let g = m.read().unwrap_or_else(|e| e.into_inner());
    Ok(safetensors_hf::tensor_map_value(&g.adapter_tensors()))
}

pub(crate) fn set_eval_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 2 {
        return err(format!("{LORA}.set_eval: expected 2 arguments"));
    }
    let m = want_lora(&args[0])?;
    let Value::Bool(eval) = &args[1] else {
        return err(format!("{LORA}.set_eval: eval must be a Bool"));
    };
    m.write().unwrap_or_else(|e| e.into_inner()).eval = *eval;
    Ok(Value::Unit)
}

pub(crate) fn merge_value(args: &[Value]) -> Result<Value, RuntimeError> {
    let m = want_lora(
        args.first()
            .ok_or_else(|| RuntimeError::new(format!("{LORA}.merge: missing model")))?,
    )?;
    merge(&mut m.write().unwrap_or_else(|e| e.into_inner())).map_err(RuntimeError::new)?;
    Ok(Value::Unit)
}

pub(crate) fn unmerge_value(args: &[Value]) -> Result<Value, RuntimeError> {
    let m = want_lora(
        args.first()
            .ok_or_else(|| RuntimeError::new(format!("{LORA}.unmerge: missing model")))?,
    )?;
    unmerge(&mut m.write().unwrap_or_else(|e| e.into_inner())).map_err(RuntimeError::new)?;
    Ok(Value::Unit)
}

pub(crate) fn merged_model_value(args: &[Value]) -> Result<Value, RuntimeError> {
    let m = want_lora(
        args.first()
            .ok_or_else(|| RuntimeError::new(format!("{LORA}.merged_model: missing model")))?,
    )?;
    let g = m.read().unwrap_or_else(|e| e.into_inner());
    merged_model(&g)
        .map(|m| Value::Native(Native::CausalLM(Arc::new(m))))
        .map_err(RuntimeError::new)
}

pub(crate) fn method(
    m: &Arc<RwLock<LoRAModel>>,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    match name {
        "set_eval" => set_eval_value(&[
            Value::Native(Native::LoRAModel(Arc::clone(m))),
            args[0].clone(),
        ]),
        "merge" => merge_value(&[Value::Native(Native::LoRAModel(Arc::clone(m)))]),
        "unmerge" => unmerge_value(&[Value::Native(Native::LoRAModel(Arc::clone(m)))]),
        "merged_model" => merged_model_value(&[Value::Native(Native::LoRAModel(Arc::clone(m)))]),
        "save_adapter" | "load_adapter" | "save_merged" => {
            let dir = crate::std_impl::want_str(&args[0])?;
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            match name {
                "save_adapter" => save_adapter(&g, &dir)
                    .map(|_| Value::Unit)
                    .map_err(RuntimeError::new),
                "load_adapter" => {
                    drop(g);
                    let mut g = m.write().unwrap_or_else(|e| e.into_inner());
                    load_adapter(&mut g, &dir)
                        .map(|_| Value::Unit)
                        .map_err(RuntimeError::new)
                }
                _ => save_merged(&g, &dir)
                    .map(|_| Value::Unit)
                    .map_err(RuntimeError::new),
            }
        }
        "forward" | "logits" => {
            let ids_t = match &args[0] {
                Value::Tensor(t) => t,
                _ => return err(format!("LoRAModel.{name}: expected Tensor input_ids")),
            };
            let ids = tensor_i64(ids_t)?;
            let b = ids_t.shape[0];
            let t = ids_t.shape[1];
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            g.logits(&ids, b, t).map(|t| Value::Tensor(Arc::new(t)))
        }
        "sft_loss" => {
            let batch = want_batch(&args[0])?;
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            sft_loss(&g, &batch).map(|t| Value::Tensor(Arc::new(t)))
        }
        other => err(format!("LoRAModel has no method `{other}`")),
    }
}

pub(crate) fn sft_loss_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 2 {
        return err(format!("{LORA}.sft_loss: expected 2 arguments"));
    }
    let m = want_lora(&args[0])?;
    let batch = want_batch(&args[1])?;
    let g = m.read().unwrap_or_else(|e| e.into_inner());
    sft_loss(&g, &batch).map(|t| Value::Tensor(Arc::new(t)))
}

pub(crate) fn trainer_new(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(2..=5).contains(&args.len()) {
        return err(format!("{LORA}.Trainer::new: expected 2 to 5 arguments"));
    }
    let _m = want_lora(&args[0])?;
    let native_opt = match &args[1] {
        Value::Native(Native::Opt(o)) => Some(o.read().unwrap_or_else(|e| e.into_inner()).clone()),
        Value::Native(Native::OptV2(o)) => Some(crate::optim_v2::to_native_adamw(o)),
        _ => None,
    };
    let Some(o) = native_opt else {
        return err(format!("{LORA}.Trainer::new: optimizer must be AdamW"));
    };
    let sched = match args.get(2) {
        None => None,
        Some(Value::Enum(e)) if e.variant == "None" => None,
        Some(Value::Native(Native::Schedule(s))) => {
            Some(s.read().unwrap_or_else(|e| e.into_inner()).clone())
        }
        Some(Value::Native(Native::ScheduleV2(s))) => {
            Some(crate::optim_v2::to_native_schedule(s, o.lr))
        }
        _ => {
            return err(format!(
                "{LORA}.Trainer::new: schedule must be CosineSchedule?"
            ));
        }
    };
    let accum = match args.get(3) {
        None => 1,
        Some(Value::Int(n)) if *n > 0 => *n as usize,
        _ => return err(format!("{LORA}.Trainer::new: accum must be a positive Int")),
    };
    let seed = match args.get(4) {
        None => 0,
        Some(Value::Int(n)) => *n,
        _ => return err(format!("{LORA}.Trainer::new: seed must be an Int")),
    };
    let t = LoraTrainer::new(o, sched, accum, seed).map_err(RuntimeError::new)?;
    Ok(Value::Native(Native::LoraTrainer(Arc::new(RwLock::new(t)))))
}

pub(crate) fn train_step_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(3..=4).contains(&args.len()) {
        return err(format!("{LORA}.train_step: expected 3 to 4 arguments"));
    }
    let Value::Native(Native::LoraTrainer(tr)) = &args[0] else {
        return err(format!("{LORA}.train_step: trainer must be a LoraTrainer"));
    };
    let m = want_lora(&args[1])?;
    let batch = want_batch(&args[2])?;
    let clip = match args.get(3) {
        None => 1.0,
        Some(Value::Float(f)) => *f,
        Some(Value::Int(i)) => *i as f64,
        _ => return err(format!("{LORA}.train_step: max_grad_norm must be a Float")),
    };
    let mut t = tr.write().unwrap_or_else(|e| e.into_inner());
    let mut model = m.write().unwrap_or_else(|e| e.into_inner());
    let loss = t.micro_batch(&mut model, &batch, clip)?;
    Ok(match loss {
        Some(v) => Value::some(Value::Float(v)),
        None => Value::none(),
    })
}

pub(crate) fn trainer_method(
    t: &Arc<RwLock<LoraTrainer>>,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("LoraTrainer.{name} takes no arguments"));
    }
    let g = t.read().unwrap_or_else(|e| e.into_inner());
    Ok(match name {
        "step" => Value::Int(g.step),
        "lr" => Value::Float(g.schedule.as_ref().map(|s| s.lr()).unwrap_or(g.opt.lr)),
        "optimizer" => Value::Native(Native::Opt(Arc::new(RwLock::new(g.opt.clone())))),
        "rng_state" => Value::vec(
            g.rng
                .state()
                .iter()
                .map(|&x| Value::Int(x as i64))
                .collect(),
        ),
        "rng" => Value::Native(Native::Generator(Arc::new(GeneratorVal::from_state(
            g.rng.state(),
        )))),
        other => return err(format!("LoraTrainer has no method `{other}`")),
    })
}

/// Returns a plain `CausalLM` for evaluation/generation with adapters applied, dequantizing an
/// NF4 base to the compute dtype first so `merge` can fold the LoRA delta.
pub fn merged_eval_model(model: &LoRAModel) -> Result<CausalLM, String> {
    if !model.base.is_nf4() {
        return merged_model(model);
    }
    let mut base = model.base.clone();
    let dtype = base.compute_dtype.clone().unwrap_or_else(|| "bf16".into());
    let nf4 = base.nf4.clone();
    for (key, q) in &nf4 {
        let vals: Vec<f32> = q
            .dequantize_f32()
            .into_iter()
            .map(|x| quant_f32(x, &dtype))
            .collect();
        let t = match dtype.as_str() {
            "f16" => TensorVal::from_f16(q.shape.clone(), vals),
            _ => TensorVal::from_bf16(q.shape.clone(), vals),
        };
        base = with_replaced_weight(&base, key, Arc::new(t))?;
    }
    base.nf4.clear();
    base.compute_dtype = None;
    let mut copy = model.clone();
    copy.base = base;
    copy.merged = false;
    copy.merge_delta.clear();
    merge(&mut copy)?;
    Ok(copy.base)
}

fn quant_f32(x: f32, dtype: &str) -> f32 {
    match dtype {
        "f16" => half::f16::from_f32(x).to_f32(),
        _ => half::bf16::from_f32(x).to_f32(),
    }
}
