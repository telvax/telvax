//! Native decoder-only Transformer and Hugging Face config/weights (RFC 0052, #626 / #627).
//!
//! `Config` reads a Hugging Face `config.json` (Qwen2 / Llama) and validates the geometry that
//! the forward equations need. `CausalLM` maps HF parameter keys onto the layer components;
//! weights stay in their file dtype while compute follows the RFC 0048 `f32` accumulation contract
//! (or `f64` when an operand is `f64`), batched pairwise-128 in `runtime/src/accum.rs`.
//! `KVCache` holds per-layer key/value tensors across generation steps.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, RwLock};

use serde_json::Value as Json;

use crate::RuntimeError;
use crate::accum::{Acc, pairwise_dot_strided, pairwise_sum_by};
use crate::quantization::{QuantizedTensor, round_compute};
use crate::safetensors_hf::{self, HfDtype};
use crate::value::{Native, TensorVal, Value};

const LOAD_CONFIG: &str = "std.transformer.load_config";
const LOAD: &str = "std.transformer.load";
const FORWARD: &str = "std.transformer.forward";
const GENERATE: &str = "std.transformer.generate";
const CACHE: &str = "std.transformer.KVCache";
const SUPPORTED_ARCH: &str = "Qwen2ForCausalLM, LlamaForCausalLM";

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

#[derive(Debug, Clone)]
pub struct RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub vocab_size: usize,
    pub max_position_embeddings: Option<usize>,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub eos_token_id: Option<i64>,
}

fn get_usize(j: &Json, key: &str) -> Result<Option<usize>, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("{LOAD_CONFIG}: `{key}` must be a positive integer")),
    }
}

fn get_f64(j: &Json, key: &str) -> Result<Option<f64>, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{LOAD_CONFIG}: `{key}` must be a number")),
    }
}

fn required_usize(j: &Json, key: &str) -> Result<usize, String> {
    get_usize(j, key)?.ok_or_else(|| format!("{LOAD_CONFIG}: missing `{key}` in config.json"))
}

fn required_f64(j: &Json, key: &str) -> Result<f64, String> {
    get_f64(j, key)?.ok_or_else(|| format!("{LOAD_CONFIG}: missing `{key}` in config.json"))
}

fn parse_rope_scaling(j: &Json) -> Result<Option<RopeScaling>, String> {
    let Some(v) = j.get("rope_scaling") else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let Json::Object(_) = v else {
        return Err(format!("{LOAD_CONFIG}: `rope_scaling` must be an object"));
    };
    let rope_type = v
        .get("rope_type")
        .or_else(|| v.get("type"))
        .and_then(Json::as_str)
        .unwrap_or("default")
        .to_string();
    if !matches!(rope_type.as_str(), "default" | "linear" | "llama3") {
        return Err(format!(
            "{LOAD_CONFIG}: unsupported rope_scaling.rope_type `{rope_type}`; supported: default, linear, llama3"
        ));
    }
    let factor = get_f64(v, "factor")?.unwrap_or(1.0);
    let low_freq_factor = get_f64(v, "low_freq_factor")?.unwrap_or(1.0);
    let high_freq_factor = get_f64(v, "high_freq_factor")?.unwrap_or(1.0);
    let original_max_position_embeddings =
        get_f64(v, "original_max_position_embeddings")?.unwrap_or(8192.0);
    if !factor.is_finite() || factor <= 0.0 {
        return Err(format!(
            "{LOAD_CONFIG}: rope_scaling.factor must be positive, found {factor}"
        ));
    }
    Ok(Some(RopeScaling {
        rope_type,
        factor,
        low_freq_factor,
        high_freq_factor,
        original_max_position_embeddings,
    }))
}

impl Config {
    /// Read `config.json` and validate all geometry needed by the forward equations.
    #[allow(clippy::manual_checked_ops)]
    pub(crate) fn from_file(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("{LOAD_CONFIG}: cannot read {path}: {e}"))?;
        let j: Json = serde_json::from_str(&text)
            .map_err(|e| format!("{LOAD_CONFIG}: invalid JSON in {path}: {e}"))?;
        let Json::Object(_) = &j else {
            return Err(format!("{LOAD_CONFIG}: {path} is not a JSON object"));
        };
        let architectures: Vec<String> = j
            .get("architectures")
            .and_then(Json::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Json::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if architectures.is_empty() {
            return Err(format!(
                "{LOAD_CONFIG}: missing `architectures` in config.json"
            ));
        }
        for arch in &architectures {
            if arch != "Qwen2ForCausalLM" && arch != "LlamaForCausalLM" {
                return Err(format!(
                    "{LOAD_CONFIG}: unsupported architecture `{arch}`; supported: {SUPPORTED_ARCH}"
                ));
            }
        }
        let hidden_size = required_usize(&j, "hidden_size")?;
        let num_hidden_layers = required_usize(&j, "num_hidden_layers")?;
        let num_attention_heads = required_usize(&j, "num_attention_heads")?;
        let intermediate_size = required_usize(&j, "intermediate_size")?;
        let rope_theta = required_f64(&j, "rope_theta")?;
        let rms_norm_eps = required_f64(&j, "rms_norm_eps")?;
        let vocab_size = required_usize(&j, "vocab_size")?;
        let num_key_value_heads = get_usize(&j, "num_key_value_heads")?;
        let head_dim = get_usize(&j, "head_dim")?;
        let max_position_embeddings = get_usize(&j, "max_position_embeddings")?;
        let tie_word_embeddings = j
            .get("tie_word_embeddings")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let eos_token_id = match j.get("eos_token_id") {
            Some(Json::Number(n)) => n.as_i64(),
            Some(Json::Array(a)) => a.first().and_then(Json::as_i64),
            _ => None,
        };
        let rope_scaling = parse_rope_scaling(&j)?;
        let cfg = Self {
            architectures,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: num_key_value_heads.unwrap_or(num_attention_heads),
            intermediate_size,
            head_dim: head_dim.unwrap_or_else(|| {
                if num_attention_heads == 0 {
                    0
                } else {
                    hidden_size / num_attention_heads
                }
            }),
            rope_theta,
            rope_scaling,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            eos_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        for (what, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.num_attention_heads),
            ("intermediate_size", self.intermediate_size),
        ] {
            if value == 0 {
                return Err(format!(
                    "{LOAD_CONFIG}: {what} must be positive, found {value}"
                ));
            }
        }
        if self.num_hidden_layers < 1 {
            return Err(format!(
                "{LOAD_CONFIG}: num_hidden_layers must be >= 1, found {}",
                self.num_hidden_layers
            ));
        }
        if self.rope_theta <= 0.0 || !self.rope_theta.is_finite() {
            return Err(format!(
                "{LOAD_CONFIG}: rope_theta must be positive, found {}",
                self.rope_theta
            ));
        }
        if self.rms_norm_eps <= 0.0 || !self.rms_norm_eps.is_finite() {
            return Err(format!(
                "{LOAD_CONFIG}: rms_norm_eps must be positive, found {}",
                self.rms_norm_eps
            ));
        }
        if self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "{LOAD_CONFIG}: num_attention_heads {} is not divisible by num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim * self.num_attention_heads != self.hidden_size {
            return Err(format!(
                "{LOAD_CONFIG}: head_dim {} * num_attention_heads {} does not match hidden_size {}",
                self.head_dim, self.num_attention_heads, self.hidden_size
            ));
        }
        Ok(())
    }

    /// Reconstruct a Hugging Face `config.json` from the validated fields.
    pub fn to_hf_json(&self) -> String {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "architectures".into(),
            Json::Array(
                self.architectures
                    .iter()
                    .map(|a| Json::String(a.clone()))
                    .collect(),
            ),
        );
        obj.insert("hidden_size".into(), Json::from(self.hidden_size));
        obj.insert(
            "num_hidden_layers".into(),
            Json::from(self.num_hidden_layers),
        );
        obj.insert(
            "num_attention_heads".into(),
            Json::from(self.num_attention_heads),
        );
        obj.insert(
            "num_key_value_heads".into(),
            Json::from(self.num_key_value_heads),
        );
        obj.insert(
            "intermediate_size".into(),
            Json::from(self.intermediate_size),
        );
        obj.insert("head_dim".into(), Json::from(self.head_dim));
        obj.insert("rope_theta".into(), Json::from(self.rope_theta));
        obj.insert("rms_norm_eps".into(), Json::from(self.rms_norm_eps));
        obj.insert("vocab_size".into(), Json::from(self.vocab_size));
        obj.insert(
            "tie_word_embeddings".into(),
            Json::Bool(self.tie_word_embeddings),
        );
        if let Some(x) = self.max_position_embeddings {
            obj.insert("max_position_embeddings".into(), Json::from(x));
        }
        if let Some(x) = self.eos_token_id {
            obj.insert("eos_token_id".into(), Json::from(x));
        }
        if let Some(r) = &self.rope_scaling {
            obj.insert(
                "rope_scaling".into(),
                serde_json::json!({
                    "rope_type": r.rope_type, "factor": r.factor,
                    "low_freq_factor": r.low_freq_factor, "high_freq_factor": r.high_freq_factor,
                    "original_max_position_embeddings": r.original_max_position_embeddings,
                }),
            );
        }
        serde_json::to_string_pretty(&Json::Object(obj)).unwrap_or_else(|_| "{}".into())
    }

    /// Inverse RoPE frequencies for `j = 0 .. head_dim/2`, with Qwen/Llama scaling.
    pub(crate) fn inv_freq(&self) -> Vec<f64> {
        let half = self.head_dim / 2;
        let mut inv: Vec<f64> = (0..half)
            .map(|j| 1.0 / self.rope_theta.powf((2 * j) as f64 / self.head_dim as f64))
            .collect();
        if let Some(scale) = &self.rope_scaling {
            match scale.rope_type.as_str() {
                "linear" => {
                    for f in &mut inv {
                        *f /= scale.factor;
                    }
                }
                "llama3" => {
                    let low_wavelen =
                        scale.original_max_position_embeddings / scale.low_freq_factor;
                    let high_wavelen =
                        scale.original_max_position_embeddings / scale.high_freq_factor;
                    for f in &mut inv {
                        let wavelen = 2.0 * std::f64::consts::PI / *f;
                        if wavelen < high_wavelen {
                            *f /= scale.factor;
                        } else if wavelen <= low_wavelen {
                            let smooth = (scale.original_max_position_embeddings / wavelen
                                - scale.low_freq_factor)
                                / (scale.high_freq_factor - scale.low_freq_factor);
                            *f = (1.0 - smooth) * (*f / scale.factor) + smooth * *f;
                        }
                    }
                }
                _ => {}
            }
        }
        inv
    }
}

/// Accessors of `std.transformer.Config`.
pub(crate) fn config_method(c: &Config, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("Config.{name} takes no arguments"));
    }
    Ok(match name {
        "architectures" => Value::vec(
            c.architectures
                .iter()
                .map(|s| Value::str(s.as_str()))
                .collect(),
        ),
        "hidden_size" => Value::Int(c.hidden_size as i64),
        "num_hidden_layers" => Value::Int(c.num_hidden_layers as i64),
        "num_attention_heads" => Value::Int(c.num_attention_heads as i64),
        "num_key_value_heads" => Value::Int(c.num_key_value_heads as i64),
        "intermediate_size" => Value::Int(c.intermediate_size as i64),
        "head_dim" => Value::Int(c.head_dim as i64),
        "rope_theta" => Value::Float(c.rope_theta),
        "rope_scaling" => match &c.rope_scaling {
            None => Value::Native(Native::Json(Arc::new(Json::Null))),
            Some(r) => {
                let mut obj = serde_json::Map::new();
                obj.insert("rope_type".into(), Json::String(r.rope_type.clone()));
                obj.insert("factor".into(), Json::from(r.factor));
                obj.insert("low_freq_factor".into(), Json::from(r.low_freq_factor));
                obj.insert("high_freq_factor".into(), Json::from(r.high_freq_factor));
                obj.insert(
                    "original_max_position_embeddings".into(),
                    Json::from(r.original_max_position_embeddings),
                );
                Value::Native(Native::Json(Arc::new(Json::Object(obj))))
            }
        },
        "vocab_size" => Value::Int(c.vocab_size as i64),
        "max_position_embeddings" => {
            Value::option(c.max_position_embeddings.map(|n| Value::Int(n as i64)))
        }
        "rms_norm_eps" => Value::Float(c.rms_norm_eps),
        "tie_word_embeddings" => Value::Bool(c.tie_word_embeddings),
        "eos_token_id" => Value::option(c.eos_token_id.map(Value::Int)),
        other => return err(format!("Config has no method `{other}`")),
    })
}

#[derive(Debug, Clone)]
pub struct Block {
    pub input_norm: Arc<TensorVal>,
    pub q: Arc<TensorVal>,
    pub k: Arc<TensorVal>,
    pub v: Arc<TensorVal>,
    pub o: Arc<TensorVal>,
    pub post_norm: Arc<TensorVal>,
    pub gate: Arc<TensorVal>,
    pub up: Arc<TensorVal>,
    pub down: Arc<TensorVal>,
}

/// A mapped Hugging Face causal language model, with weights still in their file dtype.
#[derive(Debug, Clone)]
pub struct CausalLM {
    pub config: Config,
    pub embed: Arc<TensorVal>,
    pub blocks: Vec<Block>,
    pub norm: Arc<TensorVal>,
    pub head: Arc<TensorVal>,
    /// NF4 quantized frozen linear weights, keyed by Hugging Face parameter name (RFC 0053).
    pub nf4: BTreeMap<String, Arc<QuantizedTensor>>,
    /// Compute dtype selected by `quantize_model_nf4` (`bf16` or `f16`).
    pub compute_dtype: Option<String>,
    /// Source model directory, used by `std.lora.save_merged` to copy the tokenizer.
    pub dir: Option<String>,
}

/// Compute dtype: `f64` when any weight or the input is `f64`, otherwise `f32` (RFC 0048).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalcDType {
    F32,
    F64,
}

impl CausalLM {
    pub(crate) fn dtype(&self) -> CalcDType {
        let t = |x: &TensorVal| safetensors_hf::dtype_of(x);
        let mut f64 = t(&self.embed) == HfDtype::F64
            || t(&self.norm) == HfDtype::F64
            || t(&self.head) == HfDtype::F64;
        for b in &self.blocks {
            for w in [
                &b.input_norm,
                &b.q,
                &b.k,
                &b.v,
                &b.o,
                &b.post_norm,
                &b.gate,
                &b.up,
                &b.down,
            ] {
                f64 |= t(w) == HfDtype::F64;
            }
        }
        if self.compute_dtype.is_some() {
            return CalcDType::F32;
        }
        if f64 { CalcDType::F64 } else { CalcDType::F32 }
    }

    /// Whether any frozen base linear is stored as NF4 codes.
    pub fn is_nf4(&self) -> bool {
        !self.nf4.is_empty()
    }

    /// The frozen base linear tensor of a Hugging Face projection key.
    pub fn linear_weight(&self, key: &str) -> Result<&Arc<TensorVal>, String> {
        let (layer, suffix) = key
            .strip_prefix("model.layers.")
            .and_then(|rest| rest.split_once('.'))
            .ok_or_else(|| format!("unknown linear projection `{key}`"))?;
        let l: usize = layer
            .parse()
            .map_err(|_| format!("unknown linear projection `{key}`"))?;
        let b = self
            .blocks
            .get(l)
            .ok_or_else(|| format!("unknown linear projection `{key}`"))?;
        Ok(match suffix {
            "self_attn.q_proj.weight" => &b.q,
            "self_attn.k_proj.weight" => &b.k,
            "self_attn.v_proj.weight" => &b.v,
            "self_attn.o_proj.weight" => &b.o,
            "mlp.gate_proj.weight" => &b.gate,
            "mlp.up_proj.weight" => &b.up,
            "mlp.down_proj.weight" => &b.down,
            _ => return Err(format!("unknown linear projection `{key}`")),
        })
    }

    /// The `f32` values of a frozen base linear, using NF4 dequantization when present.
    pub fn weight_f32(&self, key: &str) -> Result<Vec<f32>, String> {
        if let Some(q) = self.nf4.get(key) {
            let dtype = self.compute_dtype.as_deref().unwrap_or("bf16");
            return Ok(q
                .dequantize_f32()
                .into_iter()
                .map(|x| round_compute(x, dtype))
                .collect());
        }
        Ok(self.linear_weight(key)?.to_f32_vec())
    }

    /// All named HF parameter tensors as a `BTreeMap` (for safetensors writers).
    pub(crate) fn params_map(&self) -> BTreeMap<String, Arc<TensorVal>> {
        let mut out: BTreeMap<String, Arc<TensorVal>> = BTreeMap::new();
        out.insert("model.embed_tokens.weight".into(), Arc::clone(&self.embed));
        for (i, b) in self.blocks.iter().enumerate() {
            let p = format!("model.layers.{i}");
            out.insert(
                format!("{p}.input_layernorm.weight"),
                Arc::clone(&b.input_norm),
            );
            out.insert(format!("{p}.self_attn.q_proj.weight"), Arc::clone(&b.q));
            out.insert(format!("{p}.self_attn.k_proj.weight"), Arc::clone(&b.k));
            out.insert(format!("{p}.self_attn.v_proj.weight"), Arc::clone(&b.v));
            out.insert(format!("{p}.self_attn.o_proj.weight"), Arc::clone(&b.o));
            out.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Arc::clone(&b.post_norm),
            );
            out.insert(format!("{p}.mlp.gate_proj.weight"), Arc::clone(&b.gate));
            out.insert(format!("{p}.mlp.up_proj.weight"), Arc::clone(&b.up));
            out.insert(format!("{p}.mlp.down_proj.weight"), Arc::clone(&b.down));
        }
        out.insert("model.norm.weight".into(), Arc::clone(&self.norm));
        if self.config.tie_word_embeddings {
            out.insert("lm_head.weight".into(), Arc::clone(&self.embed));
        }
        out
    }

    /// All named HF parameter tensors (aliases share their buffer).
    pub(crate) fn params(&self) -> Value {
        safetensors_hf::tensor_map_value(&self.params_map())
    }
}

/// Map all HF keys from a safetensors map into `CausalLM`, with named errors.
pub(crate) fn load_model(
    config: Config,
    tensors: &BTreeMap<String, Arc<TensorVal>>,
    strict: bool,
) -> Result<CausalLM, String> {
    let c = &config;
    let (c_dim, h, hkv, d, i_dim, v, layers) = (
        c.hidden_size,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim,
        c.intermediate_size,
        c.vocab_size,
        c.num_hidden_layers,
    );
    let mut expected: Vec<(String, Vec<usize>)> = Vec::new();
    expected.push(("model.embed_tokens.weight".into(), vec![v, c_dim]));
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        expected.push((format!("{p}.input_layernorm.weight"), vec![c_dim]));
        expected.push((format!("{p}.self_attn.q_proj.weight"), vec![h * d, c_dim]));
        expected.push((format!("{p}.self_attn.k_proj.weight"), vec![hkv * d, c_dim]));
        expected.push((format!("{p}.self_attn.v_proj.weight"), vec![hkv * d, c_dim]));
        expected.push((format!("{p}.self_attn.o_proj.weight"), vec![c_dim, h * d]));
        expected.push((format!("{p}.post_attention_layernorm.weight"), vec![c_dim]));
        expected.push((format!("{p}.mlp.gate_proj.weight"), vec![i_dim, c_dim]));
        expected.push((format!("{p}.mlp.up_proj.weight"), vec![i_dim, c_dim]));
        expected.push((format!("{p}.mlp.down_proj.weight"), vec![c_dim, i_dim]));
    }
    expected.push(("model.norm.weight".into(), vec![c_dim]));
    if !c.tie_word_embeddings || !tensors.contains_key("model.embed_tokens.weight") {
        expected.push(("lm_head.weight".into(), vec![v, c_dim]));
    }
    let mut missing = Vec::new();
    for (k, _) in &expected {
        if !tensors.contains_key(k) {
            missing.push(k.clone());
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "{LOAD}: {} missing keys: `{}` (expected by config.json)",
            missing.len(),
            missing.join("`, `")
        ));
    }
    for (k, shape) in &expected {
        let got = &tensors[k].shape;
        if got != shape {
            return Err(format!(
                "{LOAD}: shape mismatch for `{k}`: file {got:?}, config expects {shape:?}"
            ));
        }
    }
    if strict {
        let want: HashMap<&str, ()> = expected.iter().map(|(k, _)| (k.as_str(), ())).collect();
        let unexpected: Vec<&String> = tensors
            .keys()
            .filter(|k| !want.contains_key(k.as_str()) && k.as_str() != "lm_head.weight")
            .collect();
        if !unexpected.is_empty() {
            return Err(format!(
                "{LOAD}: {} unexpected keys: `{}`",
                unexpected.len(),
                unexpected
                    .iter()
                    .map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join("`, `")
            ));
        }
    }
    let get = |k: &str| Arc::clone(&tensors[k]);
    let embed = get("model.embed_tokens.weight");
    let head = if c.tie_word_embeddings && !tensors.contains_key("lm_head.weight") {
        Arc::clone(&embed)
    } else {
        get("lm_head.weight")
    };
    let mut blocks = Vec::with_capacity(layers);
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        blocks.push(Block {
            input_norm: get(&format!("{p}.input_layernorm.weight")),
            q: get(&format!("{p}.self_attn.q_proj.weight")),
            k: get(&format!("{p}.self_attn.k_proj.weight")),
            v: get(&format!("{p}.self_attn.v_proj.weight")),
            o: get(&format!("{p}.self_attn.o_proj.weight")),
            post_norm: get(&format!("{p}.post_attention_layernorm.weight")),
            gate: get(&format!("{p}.mlp.gate_proj.weight")),
            up: get(&format!("{p}.mlp.up_proj.weight")),
            down: get(&format!("{p}.mlp.down_proj.weight")),
        });
    }
    Ok(CausalLM {
        config,
        embed,
        blocks,
        norm: get("model.norm.weight"),
        head,
        nf4: BTreeMap::new(),
        compute_dtype: None,
        dir: None,
    })
}

/// `std.transformer.load(dir, strict?)`.
pub fn load_from_dir(dir: &str, strict: bool) -> Result<CausalLM, String> {
    let config = Config::from_file(&Path::new(dir).join("config.json").to_string_lossy())?;
    let index = Path::new(dir).join("model.safetensors.index.json");
    let tensors = if index.exists() {
        safetensors_hf::load_sharded(dir)?
    } else {
        let file = Path::new(dir)
            .join("model.safetensors")
            .to_string_lossy()
            .into_owned();
        safetensors_hf::load_safetensors(&file)?
    };
    let tokenizer = Path::new(dir).join("tokenizer.json");
    let spm = Path::new(dir).join("tokenizer.model");
    if !tokenizer.exists() && !spm.exists() {
        return Err(format!("{LOAD}: tokenizer.json not found in `{dir}`"));
    }
    let mut m = load_model(config, &tensors, strict)?;
    m.dir = Some(dir.to_string());
    Ok(m)
}

/// Per-layer cache buffer in the cache's element dtype.
#[derive(Debug, Clone)]
enum CacheBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl CacheBuf {
    fn new(n: usize, dtype: CalcDType) -> Self {
        match dtype {
            CalcDType::F32 => Self::F32(vec![0.0; n]),
            CalcDType::F64 => Self::F64(vec![0.0; n]),
        }
    }
    fn write(&mut self, values: &[f64], at: usize) {
        match self {
            Self::F32(v) => {
                for (x, y) in v[at..at + values.len()].iter_mut().zip(values) {
                    *x = *y as f32;
                }
            }
            Self::F64(v) => {
                for (x, y) in v[at..at + values.len()].iter_mut().zip(values) {
                    *x = *y;
                }
            }
        }
    }
    fn read(&self, from: usize, to: usize) -> Vec<f64> {
        match self {
            Self::F32(v) => v[from..to].iter().map(|x| f64::from(*x)).collect(),
            Self::F64(v) => v[from..to].to_vec(),
        }
    }
}

#[derive(Debug)]
struct CacheInner {
    keys: Vec<CacheBuf>,
    values: Vec<CacheBuf>,
    len: usize,
}

/// `std.transformer.KVCache`: preallocated per-layer key/value buffers of shape `[B, Hkv, max_len, D]`.
#[derive(Debug)]
pub struct KVCache {
    pub config: Config,
    pub batch: usize,
    pub max_len: usize,
    pub dtype: CalcDType,
    inner: RwLock<CacheInner>,
}

impl KVCache {
    pub(crate) fn new(
        config: Config,
        batch: usize,
        max_len: usize,
        dtype_text: &str,
    ) -> Result<Self, String> {
        let dtype = match dtype_text {
            "f32" | "F32" => CalcDType::F32,
            "f64" | "F64" => CalcDType::F64,
            "f16" | "F16" | "bf16" | "BF16" => CalcDType::F32,
            other => {
                return Err(format!(
                    "{CACHE}::new: unsupported dtype `{other}`; supported: f32, f16, bf16, f64"
                ));
            }
        };
        if batch == 0 || max_len == 0 {
            return Err(format!("{CACHE}::new: batch and max_len must be positive"));
        }
        let per_layer = batch * config.num_key_value_heads * max_len * config.head_dim;
        let inner = CacheInner {
            keys: (0..config.num_hidden_layers)
                .map(|_| CacheBuf::new(per_layer, dtype))
                .collect(),
            values: (0..config.num_hidden_layers)
                .map(|_| CacheBuf::new(per_layer, dtype))
                .collect(),
            len: 0,
        };
        Ok(Self {
            config,
            batch,
            max_len,
            dtype,
            inner: RwLock::new(inner),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).len
    }

    pub(crate) fn clear(&self) {
        self.inner.write().unwrap_or_else(|e| e.into_inner()).len = 0;
    }

    fn append_values(
        &self,
        layer: usize,
        k: &[f64],
        v: &[f64],
        s: usize,
        at_pos: Option<usize>,
    ) -> Result<(), String> {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if layer >= inner.keys.len() {
            return Err(format!(
                "{CACHE}::append: layer {layer} is out of range for {} layers",
                inner.keys.len()
            ));
        }
        let pos = at_pos.unwrap_or(inner.len);
        if pos + s > self.max_len {
            return Err(format!(
                "{CACHE}::append: capacity {} exceeded by sequence length {}",
                self.max_len,
                pos + s
            ));
        }
        let per_step = self.batch * self.config.num_key_value_heads * self.config.head_dim;
        let at = pos * per_step;
        inner.keys[layer].write(k, at);
        inner.values[layer].write(v, at);
        if at_pos.is_none() {
            inner.len += s;
        }
        Ok(())
    }

    fn advance(&self, s: usize) -> Result<(), String> {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if inner.len + s > self.max_len {
            return Err(format!(
                "{CACHE}::append: capacity {} exceeded by sequence length {}",
                self.max_len,
                inner.len + s
            ));
        }
        inner.len += s;
        Ok(())
    }

    fn slice_values(
        &self,
        layer: usize,
        start: usize,
        end: usize,
        valid_len: Option<usize>,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        if layer >= inner.keys.len() {
            return Err(format!(
                "{CACHE}::slice: layer {layer} is out of range for {} layers",
                inner.keys.len()
            ));
        }
        let len = valid_len.unwrap_or(inner.len);
        if start > end || end > len || end > self.max_len {
            return Err(format!(
                "{CACHE}::slice: range [{start}, {end}) is outside cached length {len}"
            ));
        }
        let per_step = self.batch * self.config.num_key_value_heads * self.config.head_dim;
        Ok((
            inner.keys[layer].read(start * per_step, end * per_step),
            inner.values[layer].read(start * per_step, end * per_step),
        ))
    }
}

/// Methods of `KVCache`: `append`, `slice`, `len`, `clear`.
pub(crate) fn cache_method(
    c: &Arc<KVCache>,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    match name {
        "len" => Ok(Value::Int(c.len() as i64)),
        "clear" => {
            c.clear();
            Ok(Value::Unit)
        }
        "append" => {
            if args.len() != 3 {
                return err(format!("{CACHE}::append needs (layer, k, v)"));
            }
            let layer = want_int(&args[0])? as usize;
            let (k, v) = (want_tensor(&args[1])?, want_tensor(&args[2])?);
            let mut shape = vec![c.batch, c.config.num_key_value_heads, 0, c.config.head_dim];
            shape[2] = k.shape.get(2).copied().unwrap_or(0);
            if k.shape != shape || v.shape != shape {
                return err(format!(
                    "{CACHE}::append: expected k and v of shape {shape:?}, found {:?} and {:?}",
                    k.shape, v.shape
                ));
            }
            c.append_values(layer, &k.to_f64_vec(), &v.to_f64_vec(), shape[2], None)
                .map_err(RuntimeError::new)?;
            Ok(Value::Unit)
        }
        "slice" => {
            if args.len() != 3 {
                return err(format!("{CACHE}::slice needs (layer, start, end)"));
            }
            let layer = want_int(&args[0])? as usize;
            let start = want_int(&args[1])? as usize;
            let end = want_int(&args[2])? as usize;
            let (ks, vs) = c
                .slice_values(layer, start, end, None)
                .map_err(RuntimeError::new)?;
            let shape = vec![
                c.batch,
                c.config.num_key_value_heads,
                end - start,
                c.config.head_dim,
            ];
            Ok(Value::Tuple(Arc::new(vec![
                Value::Tensor(Arc::new(make_tensor(&shape, &ks, c.dtype))),
                Value::Tensor(Arc::new(make_tensor(&shape, &vs, c.dtype))),
            ])))
        }
        other => err(format!("KVCache has no method `{other}`")),
    }
}

/// Methods of `CausalLM`: `config()` and `params()`.
pub(crate) fn model_method(
    m: &CausalLM,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("CausalLM.{name} takes no arguments"));
    }
    match name {
        "config" => Ok(Value::Native(Native::TransformerConfig(Arc::new(
            m.config.clone(),
        )))),
        "params" => Ok(m.params()),
        other => err(format!("CausalLM has no method `{other}`")),
    }
}

// ---- Generic compute primitives (RFC 0048 / RFC 0050 accumulation contract) ----

pub(crate) trait Scalar:
    Acc + DivAcc + SubAcc + Copy + Default + Send + Sync + 'static
{
    fn neg_large() -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Scalar for f32 {
    fn neg_large() -> Self {
        -1e9
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Scalar for f64 {
    fn neg_large() -> Self {
        -1e9
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
}

fn to_scalars<T: Scalar>(t: &TensorVal) -> Vec<T> {
    t.to_f64_vec().into_iter().map(T::from_f64).collect()
}

fn make_tensor(shape: &[usize], values: &[f64], dtype: CalcDType) -> TensorVal {
    match dtype {
        CalcDType::F32 => {
            TensorVal::from_f32(shape.to_vec(), values.iter().map(|x| *x as f32).collect())
        }
        CalcDType::F64 => TensorVal::from_f64(shape.to_vec(), values.to_vec()),
    }
}

pub(crate) fn rms_norm<T: Scalar>(x: &[T], w: &[T], c: usize, eps: f64) -> Vec<T> {
    let mut out = Vec::with_capacity(x.len());
    let n = T::from_f64(c as f64);
    let eps_t = T::from_f64(eps);
    for row in x.chunks_exact(c) {
        let mean_sq = pairwise_sum_by(c, |j| row[j].acc_mul(row[j])).acc_div(n);
        let scale = mean_sq.acc_add(eps_t).sqrt();
        for j in 0..c {
            let v = row[j].acc_div(scale);
            out.push(v.acc_mul(w[j]));
        }
    }
    out
}

pub(crate) trait DivAcc: Acc {
    fn acc_div(self, rhs: Self) -> Self;
}
impl DivAcc for f32 {
    fn acc_div(self, rhs: Self) -> Self {
        self / rhs
    }
}
impl DivAcc for f64 {
    fn acc_div(self, rhs: Self) -> Self {
        self / rhs
    }
}

/// `x [rows, in_dim] @ W^T` where `W` is `[out_dim, in_dim]` (HF layout).
pub(crate) fn linear<T: Scalar>(
    x: &[T],
    w: &[T],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<T> {
    let mut out = Vec::with_capacity(rows * out_dim);
    for r in 0..rows {
        let xb = r * in_dim;
        for j in 0..out_dim {
            out.push(pairwise_dot_strided(x, xb, 1, w, j * in_dim, 1, in_dim));
        }
    }
    out
}

/// Rotate-half RoPE on `x` of shape `[B, T, H, D]`, positions `start .. start + T`.
pub(crate) fn apply_rope<T: Scalar>(
    x: &mut [T],
    b: usize,
    t_len: usize,
    h: usize,
    d: usize,
    start: usize,
    inv_freq: &[f64],
) {
    let half = d / 2;
    let row = b * t_len * h * d;
    for t in 0..t_len {
        let pos = (start + t) as f64;
        for j in 0..half {
            let freq = (pos * inv_freq[j]) as f32;
            let (cos, sin) = (freq.cos(), freq.sin());
            let (c, s) = (T::from_f64(f64::from(cos)), T::from_f64(f64::from(sin)));
            for head in 0..h {
                let base = row + (t * h + head) * d;
                let x1 = x[base + j];
                let x2 = x[base + j + half];
                // rotate_half([x1, x2]) = [-x2, x1]
                x[base + j] = x1.acc_mul(c).acc_sub(x2.acc_mul(s));
                x[base + j + half] = x2.acc_mul(c).acc_add(x1.acc_mul(s));
            }
        }
    }
}

pub(crate) trait SubAcc: Acc {
    fn acc_sub(self, rhs: Self) -> Self;
}
impl SubAcc for f32 {
    fn acc_sub(self, rhs: Self) -> Self {
        self - rhs
    }
}
impl SubAcc for f64 {
    fn acc_sub(self, rhs: Self) -> Self {
        self - rhs
    }
}

/// Grouped-query attention for one batch item and head. `k`/`v` are `[B, S, Hkv, D]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_head<T: Scalar>(
    q: &[T],
    k: &[T],
    v: &[T],
    b: usize,
    head: usize,
    h: usize,
    hkv: usize,
    t_len: usize,
    s_len: usize,
    d: usize,
    scale: T,
    causal: &[bool],
    attn_mask: Option<&[bool]>,
    out: &mut [T],
) {
    let kv_head = head / (h / hkv);
    let q_base = b * t_len * h * d;
    let kv_base = b * s_len * hkv * d;
    let out_base = b * t_len * h * d;
    for t in 0..t_len {
        let q_row = q_base + (t * h + head) * d;
        let mut scores = Vec::with_capacity(s_len);
        for s in 0..s_len {
            let k_row = kv_base + (s * hkv + kv_head) * d;
            let dot = pairwise_dot_strided(q, q_row, 1, k, k_row, 1, d);
            let blocked = causal[t * s_len + s] || attn_mask.is_some_and(|m| m[b * t_len + t]);
            let score = if blocked {
                T::neg_large()
            } else {
                dot.acc_mul(scale)
            };
            scores.push(score);
        }
        let m = scores.iter().copied().fold(
            T::ZERO,
            |a, x| {
                if x.to_f64() > a.to_f64() { x } else { a }
            },
        );
        let ex: Vec<T> = scores.iter().map(|x| x.acc_sub(m).exp()).collect();
        let sum = pairwise_sum_by(s_len, |s| ex[s].to_f64());
        let inv = T::from_f64(sum.recip());
        let probs: Vec<T> = ex.iter().map(|x| x.acc_mul(inv)).collect();
        let out_row = out_base + (t * h + head) * d;
        for j in 0..d {
            out[out_row + j] = pairwise_sum_by(s_len, |s| {
                let v_row = kv_base + (s * hkv + kv_head) * d;
                probs[s].acc_mul(v[v_row + j])
            });
        }
        // Keep `q_row`/`k_row` used above for clarity; `out` is in compute dtype.
        out[out_row] = T::from_f64(out[out_row].to_f64());
    }
}

pub(crate) fn silu_mul<T: Scalar>(g: &[T], u: &[T]) -> Vec<T> {
    g.iter()
        .zip(u)
        .map(|(g, u)| {
            let x = g.to_f64();
            let sig = if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                x.exp() / (1.0 + x.exp())
            };
            T::from_f64((x * sig) * u.to_f64())
        })
        .collect()
}

pub(crate) struct ForwardOutput<T> {
    pub(crate) logits: Vec<T>,
}

/// Supplies the effective `[out_dim, in_dim]` weight (or linear output) of a named projection.
pub(crate) type LinearHook<'a, T> =
    dyn Fn(&str, &[T], usize, usize, usize) -> Result<Vec<T>, RuntimeError> + 'a;

/// Default linear hook: frozen base weights, dequantized from NF4 when quantized.
pub(crate) fn default_linear<T: Scalar>(
    model: &CausalLM,
    key: &str,
    x: &[T],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<T>, RuntimeError> {
    let w: Vec<T> = if let Some(q) = model.nf4.get(key) {
        let dtype = model.compute_dtype.as_deref().unwrap_or("bf16");
        q.dequantize_f32()
            .into_iter()
            .map(|x| T::from_f64(f64::from(round_compute(x, dtype))))
            .collect()
    } else {
        to_scalars::<T>(model.linear_weight(key).map_err(RuntimeError::new)?)
    };
    Ok(linear(x, &w, rows, in_dim, out_dim))
}

/// Runs the full decoder forward with a custom linear hook (used for LoRA adapters).
pub(crate) fn forward_with_linear<T: Scalar>(
    model: &CausalLM,
    ids: &[i64],
    b: usize,
    t_len: usize,
    cache: Option<Arc<KVCache>>,
    attn_mask: Option<Vec<bool>>,
    hook: &LinearHook<'_, T>,
) -> Result<ForwardOutput<T>, RuntimeError> {
    forward_impl(model, ids, b, t_len, cache, attn_mask, hook)
}

fn forward_impl<T: Scalar>(
    model: &CausalLM,
    ids: &[i64],
    b: usize,
    t_len: usize,
    cache: Option<Arc<KVCache>>,
    attn_mask: Option<Vec<bool>>,
    hook: &LinearHook<'_, T>,
) -> Result<ForwardOutput<T>, RuntimeError> {
    let c = &model.config;
    let (c_dim, h, hkv, d, i_dim, v) = (
        c.hidden_size,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim,
        c.intermediate_size,
        c.vocab_size,
    );
    let inv_freq = c.inv_freq();
    let past_len = cache.as_ref().map_or(0, |k| k.len());
    let s_len = past_len + t_len;
    for &id in ids {
        if id < 0 || id as usize >= v {
            return err(format!(
                "{FORWARD}: input id {id} is outside vocab_size {v}"
            ));
        }
    }
    let embed = model.embed.to_f64_vec();
    let mut x = Vec::with_capacity(b * t_len * c_dim);
    for &id in ids {
        let base = id as usize * c_dim;
        for j in 0..c_dim {
            x.push(T::from_f64(embed[base + j]));
        }
    }
    let mut causal = vec![false; t_len * s_len];
    for t in 0..t_len {
        for s in 0..s_len {
            causal[t * s_len + s] = s as i64 > t as i64 + past_len as i64;
        }
    }
    let am = attn_mask.as_deref();
    let scale = T::from_f64(1.0 / (d as f64).sqrt());

    for (layer, blk) in model.blocks.iter().enumerate() {
        let norm_w = to_scalars::<T>(&blk.input_norm);
        let hn = rms_norm(&x, &norm_w, c_dim, c.rms_norm_eps);
        let rows = b * t_len;
        let pre = format!("model.layers.{layer}");
        let mut q = hook(
            &format!("{pre}.self_attn.q_proj.weight"),
            &hn,
            rows,
            c_dim,
            h * d,
        )?;
        let mut k_new = hook(
            &format!("{pre}.self_attn.k_proj.weight"),
            &hn,
            rows,
            c_dim,
            hkv * d,
        )?;
        let v_new = hook(
            &format!("{pre}.self_attn.v_proj.weight"),
            &hn,
            rows,
            c_dim,
            hkv * d,
        )?;
        // [B, T, H, D] and [B, T, Hkv, D] (head-major within each token).
        for bi in 0..b {
            apply_rope(&mut q, bi, t_len, h, d, past_len, &inv_freq);
            apply_rope(&mut k_new, bi, t_len, hkv, d, past_len, &inv_freq);
        }
        let k_all: Vec<T>;
        let v_all: Vec<T>;
        if let Some(cache) = &cache {
            cache
                .append_values(
                    layer,
                    &k_new.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
                    &v_new.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
                    t_len,
                    Some(past_len),
                )
                .map_err(RuntimeError::new)?;
            let (ks, vs) = cache
                .slice_values(layer, 0, s_len, Some(s_len))
                .map_err(RuntimeError::new)?;
            k_all = ks.into_iter().map(T::from_f64).collect();
            v_all = vs.into_iter().map(T::from_f64).collect();
        } else {
            // `k_new` and `v_new` are already `[B, T, Hkv, D]`, ready for attention.
            k_all = k_new.to_vec();
            v_all = v_new.to_vec();
        }
        let mut attn = vec![T::ZERO; b * t_len * h * d];
        for bi in 0..b {
            for head in 0..h {
                attention_head(
                    &q, &k_all, &v_all, bi, head, h, hkv, t_len, s_len, d, scale, &causal, am,
                    &mut attn,
                );
            }
        }
        let attn_out = hook(
            &format!("{pre}.self_attn.o_proj.weight"),
            &attn,
            rows,
            h * d,
            c_dim,
        )?;
        for (a, o) in x.iter_mut().zip(&attn_out) {
            *a = a.acc_add(*o);
        }
        let post_w = to_scalars::<T>(&blk.post_norm);
        let h2 = rms_norm(&x, &post_w, c_dim, c.rms_norm_eps);
        let g = hook(
            &format!("{pre}.mlp.gate_proj.weight"),
            &h2,
            rows,
            c_dim,
            i_dim,
        )?;
        let u = hook(
            &format!("{pre}.mlp.up_proj.weight"),
            &h2,
            rows,
            c_dim,
            i_dim,
        )?;
        let act = silu_mul(&g, &u);
        let ffn = hook(
            &format!("{pre}.mlp.down_proj.weight"),
            &act,
            rows,
            i_dim,
            c_dim,
        )?;
        for (a, f) in x.iter_mut().zip(&ffn) {
            *a = a.acc_add(*f);
        }
    }
    if let Some(cache) = &cache {
        cache.advance(t_len).map_err(RuntimeError::new)?;
    }
    let norm_w = to_scalars::<T>(&model.norm);
    let hn = rms_norm(&x, &norm_w, c_dim, c.rms_norm_eps);
    let head_w = to_scalars::<T>(&model.head);
    let logits = linear(&hn, &head_w, b * t_len, c_dim, v);
    Ok(ForwardOutput { logits })
}

fn want_int(v: &Value) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(i) => Ok(*i),
        other => err(format!("expected Int, found {}", other.type_name())),
    }
}

fn want_tensor(v: &Value) -> Result<&Arc<TensorVal>, RuntimeError> {
    match v {
        Value::Tensor(t) => Ok(t),
        other => err(format!("expected Tensor, found {}", other.type_name())),
    }
}

fn want_model(v: &Value) -> Result<&CausalLM, RuntimeError> {
    match v {
        Value::Native(Native::CausalLM(m)) => Ok(m),
        other => err(format!("expected CausalLM, found {}", other.type_name())),
    }
}

fn optional_cache(v: Option<&Value>) -> Result<Option<Arc<KVCache>>, RuntimeError> {
    match v {
        None => Ok(None),
        Some(Value::Native(Native::KVCache(c))) => Ok(Some(Arc::clone(c))),
        Some(Value::Enum(e)) if e.name == "Option" && e.variant == "None" => Ok(None),
        Some(Value::Enum(e)) if e.name == "Option" => match e.fields.first() {
            Some(Value::Native(Native::KVCache(c))) => Ok(Some(Arc::clone(c))),
            _ => err("Option must hold a KVCache"),
        },
        Some(other) => err(format!(
            "{FORWARD}: cache must be a KVCache, found {}",
            other.type_name()
        )),
    }
}

fn optional_bool_tensor(t: Option<&Value>) -> Result<Option<Vec<bool>>, RuntimeError> {
    match t {
        None => Ok(None),
        Some(Value::Enum(e)) if e.name == "Option" && e.variant == "None" => Ok(None),
        Some(Value::Enum(e)) if e.name == "Option" => {
            let inner = e.fields.first().map(want_tensor).transpose()?;
            match inner {
                Some(t) => Ok(Some(t.bool_vec())),
                None => Ok(None),
            }
        }
        Some(v) => {
            let t = want_tensor(v)?;
            Ok(Some(t.bool_vec()))
        }
    }
}

/// `std.transformer.forward(model, input_ids, cache?, attention_mask?) -> (logits, KVCache?)`.
pub fn forward(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(2..=4).contains(&args.len()) {
        return err(format!(
            "{FORWARD}: expected 2 to 4 arguments, found {}",
            args.len()
        ));
    }
    let model = want_model(&args[0])?;
    let ids_t = want_tensor(&args[1])?;
    if !matches!(ids_t.dtype(), arrow::datatypes::DataType::Int64) {
        return err(format!(
            "{FORWARD}: input_ids dtype must be i64, found {}",
            safetensors_hf::dtype_of(ids_t).name()
        ));
    }
    if ids_t.shape.len() != 2 {
        return err(format!(
            "{FORWARD}: input_ids must be rank 2 [B, T], found shape {:?}",
            ids_t.shape
        ));
    }
    let b = ids_t.shape[0];
    let t_len = ids_t.shape[1];
    if b == 0 || t_len == 0 {
        return err(format!(
            "{FORWARD}: batch and sequence length must be positive"
        ));
    }
    let cache = optional_cache(args.get(2))?;
    let attn_mask = optional_bool_tensor(args.get(3))?;
    if let Some(m) = &attn_mask
        && m.len() != b * t_len
    {
        return err(format!(
            "{FORWARD}: attention_mask has {} entries, expected {}",
            m.len(),
            b * t_len
        ));
    }
    if let Some(c) = &cache {
        if c.batch != b {
            return err(format!(
                "{FORWARD}: KVCache batch {} does not match input batch {b}",
                c.batch
            ));
        }
        if c.config.num_hidden_layers != model.config.num_hidden_layers
            || c.config.num_key_value_heads != model.config.num_key_value_heads
            || c.config.head_dim != model.config.head_dim
        {
            return err(format!(
                "{FORWARD}: KVCache does not match the model config"
            ));
        }
        if c.len() + t_len > c.max_len {
            return err(format!(
                "{FORWARD}: KVCache capacity {} exceeded by sequence length {}",
                c.max_len,
                c.len() + t_len
            ));
        }
    }
    let ids = ids_t
        .array
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .expect("i64 ids")
        .values()
        .to_vec();
    let dtype = model.dtype();
    let out_cache = cache.clone();
    let shape = vec![b, t_len, model.config.vocab_size];
    let hook32 = |key: &str, x: &[f32], rows: usize, ind: usize, outd: usize| {
        default_linear::<f32>(model, key, x, rows, ind, outd)
    };
    let hook64 = |key: &str, x: &[f64], rows: usize, ind: usize, outd: usize| {
        default_linear::<f64>(model, key, x, rows, ind, outd)
    };
    let logits_t = match dtype {
        CalcDType::F32 => TensorVal::from_f32(
            shape.clone(),
            forward_impl::<f32>(model, &ids, b, t_len, cache, attn_mask, &hook32)?.logits,
        ),
        CalcDType::F64 => TensorVal::from_f64(
            shape.clone(),
            forward_impl::<f64>(model, &ids, b, t_len, cache, attn_mask, &hook64)?.logits,
        ),
    };
    Ok(Value::Tuple(Arc::new(vec![
        Value::Tensor(Arc::new(logits_t)),
        Value::option(out_cache.map(|c| Value::Native(Native::KVCache(c)))),
    ])))
}

/// Lowest-index tie-breaking argmax, matching `std.tensor.argmax`.
fn argmax_last(logits: &TensorVal) -> Result<i64, RuntimeError> {
    let v = logits.to_f64_vec();
    if v.is_empty() {
        return err(format!("{GENERATE}: empty logits"));
    }
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    Ok(best as i64)
}

/// `std.transformer.generate(...)`.
pub(crate) fn generate(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(4..=9).contains(&args.len()) {
        return err(format!(
            "{GENERATE}: expected 4 to 9 arguments, found {}",
            args.len()
        ));
    }
    let model = want_model(&args[0])?;
    let Value::Native(Native::Tokenizer(tok)) = &args[1] else {
        return err(format!(
            "{GENERATE}: tokenizer must be a std.tokenize.Tokenizer, found {}",
            args[1].type_name()
        ));
    };
    let prompt = match &args[2] {
        Value::Str(s) => s,
        other => {
            return err(format!(
                "{GENERATE}: prompt must be Text, found {}",
                other.type_name()
            ));
        }
    };
    let max_new = want_int(&args[3])?;
    if max_new <= 0 {
        return err(format!(
            "{GENERATE}: max_new_tokens must be positive, found {max_new}"
        ));
    }
    let temperature = match args.get(4) {
        Some(Value::Float(x)) => *x,
        Some(_) => return err(format!("{GENERATE}: temperature must be a Float")),
        None => 1.0,
    };
    if !temperature.is_finite() || temperature <= 0.0 {
        return err(format!(
            "{GENERATE}: temperature must be positive, found {temperature}"
        ));
    }
    let top_p = match args.get(5) {
        Some(Value::Float(x)) => *x,
        Some(_) => return err(format!("{GENERATE}: top_p must be a Float")),
        None => 1.0,
    };
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return err(format!(
            "{GENERATE}: top_p must be in (0, 1], found {top_p}"
        ));
    }
    let top_k = match args.get(6) {
        Some(v) => want_int(v)?,
        None => 0,
    };
    if top_k < 0 {
        return err(format!(
            "{GENERATE}: top_k must be non-negative, found {top_k}"
        ));
    }
    let seed = match args.get(7) {
        Some(v) => want_int(v)?,
        None => 0,
    };
    let cache = optional_cache(args.get(8))?;
    let eos = model.config.eos_token_id.ok_or_else(|| {
        RuntimeError::new(format!(
            "{GENERATE}: eos_token_id is not set in config.json"
        ))
    })?;
    if let Some(max_pos) = model.config.max_position_embeddings {
        let encoded = tok
            .0
            .encode(&**prompt, true)
            .map_err(|e| RuntimeError::new(format!("{GENERATE}: cannot encode prompt: {e}")))?;
        if (cache.as_ref().map_or(0, |c| c.len()) + encoded.get_ids().len()) > max_pos {
            return err(format!(
                "{GENERATE}: prompt length {} exceeds max_position_embeddings {max_pos}",
                encoded.get_ids().len()
            ));
        }
    }
    let ids: Vec<i64> = tok
        .0
        .encode(&**prompt, true)
        .map_err(|e| RuntimeError::new(format!("{GENERATE}: cannot encode prompt: {e}")))?
        .get_ids()
        .iter()
        .map(|&i| i64::from(i))
        .collect();
    if ids.is_empty() {
        return err(format!("{GENERATE}: prompt encoded to zero tokens"));
    }
    let greedy = temperature == 1.0 && top_p == 1.0 && top_k == 0;
    let generator = if greedy {
        None
    } else {
        Some(Arc::new(crate::value::GeneratorVal::new(seed)))
    };
    let mut cache = cache;
    let mut next = ids.clone();
    let mut output = ids.clone();
    for step in 0..max_new as usize {
        let input = match &cache {
            Some(_) if step > 0 => next.clone(),
            _ => {
                if step == 0 {
                    ids.clone()
                } else {
                    next.clone()
                }
            }
        };
        let t_len = input.len();
        let ids_t = TensorVal::from_i64(vec![1, t_len], input.clone());
        let pair = forward(&[
            Value::Native(Native::CausalLM(Arc::new(model.clone()))),
            Value::Tensor(Arc::new(ids_t)),
            cache.as_ref().map_or(Value::none(), |c| {
                Value::some(Value::Native(Native::KVCache(Arc::clone(c))))
            }),
        ])?;
        let Value::Tuple(ref tuple) = pair else {
            unreachable!()
        };
        cache = match tuple.get(1) {
            Some(Value::Enum(e)) if e.variant == "Some" => match e.fields.first() {
                Some(Value::Native(Native::KVCache(c))) => Some(Arc::clone(c)),
                _ => None,
            },
            _ => None,
        };
        let Value::Tensor(lt) = &tuple[0] else {
            unreachable!()
        };
        let last_row = lt.shape.last().copied().unwrap_or(0);
        let last: Vec<f64> = if lt.shape.len() == 3 && lt.shape[0] == 1 {
            lt.to_f64_vec()[(t_len - 1) * last_row..].to_vec()
        } else {
            lt.to_f64_vec()
        };
        let row_t = match model.dtype() {
            CalcDType::F32 => {
                TensorVal::from_f32(vec![last_row], last.iter().map(|x| *x as f32).collect())
            }
            CalcDType::F64 => TensorVal::from_f64(vec![last_row], last),
        };
        let token = if greedy {
            argmax_last(&row_t)?
        } else {
            let rng = generator.as_ref().unwrap();
            match crate::tensor::sample_from_value(
                &Value::Tensor(Arc::new(row_t)),
                rng,
                temperature,
                top_p,
                top_k as usize,
            )? {
                Value::Int(i) => i,
                other => return err(format!("{GENERATE}: sample returned {}", other.type_name())),
            }
        };
        if token == eos {
            break;
        }
        output.push(token);
        next = vec![token];
    }
    tok.0
        .decode(&output.iter().map(|i| *i as u32).collect::<Vec<_>>(), true)
        .map(Value::str)
        .map_err(|e| RuntimeError::new(format!("{GENERATE}: cannot decode: {e}")))
}

impl HfDtype {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::Bool => "bool",
        }
    }
}

/// Build a `std.tokenize.Tokenizer` value from a `tokenizer.json` or `tokenizer.model` path.
#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
pub fn tokenizer_value(path: &str) -> Result<Value, String> {
    match tokenizers::Tokenizer::from_file(path) {
        Ok(t) => Ok(Value::Native(Native::Tokenizer(Arc::new(
            crate::onnx::TokenizerVal(t),
        )))),
        Err(e) => Err(format!("cannot read the tokenizer {path}: {e}")),
    }
}

#[cfg(not(any(feature = "onnx", feature = "onnx-dynamic")))]
pub fn tokenizer_value(_path: &str) -> Result<Value, String> {
    Err("std.tokenize is in the telvax-onnx build of Telvax".into())
}

/// End-to-end CPU inference used by `telvax infer` and `telvax chat`.
pub fn infer(
    dir: &str,
    prompt: &str,
    max_new_tokens: i64,
    temperature: f64,
    top_p: f64,
    top_k: i64,
    seed: i64,
) -> Result<String, String> {
    let model = load_from_dir(dir, false)?;
    let path = Path::new(dir).join("tokenizer.json");
    let tok_path = if path.exists() {
        path
    } else {
        Path::new(dir).join("tokenizer.model")
    };
    let tok = tokenizer_value(&tok_path.to_string_lossy())?;
    let args = vec![
        Value::Native(Native::CausalLM(Arc::new(model))),
        tok,
        Value::str(prompt),
        Value::Int(max_new_tokens),
        Value::Float(temperature),
        Value::Float(top_p),
        Value::Int(top_k),
        Value::Int(seed),
    ];
    match generate(&args) {
        Ok(Value::Str(s)) => Ok(s.to_string()),
        Ok(other) => Err(format!(
            "{GENERATE}: expected Text, got {}",
            other.type_name()
        )),
        Err(e) => Err(e.message),
    }
}

/// `std.quantization.quantize_model_nf4(model, compute_dtype?, block_size?, double_quant?)`.
pub fn quantize_model_nf4(
    model: &CausalLM,
    compute_dtype: &str,
    block_size: usize,
    double_quant: bool,
) -> Result<CausalLM, String> {
    if compute_dtype != "bf16" && compute_dtype != "f16" {
        return Err(format!(
            "std.quantization.quantize_model_nf4: compute_dtype must be `bf16` or `f16`, found `{compute_dtype}`"
        ));
    }
    let mut out = model.clone();
    let mut nf4 = std::collections::BTreeMap::new();
    for (i, _) in model.blocks.iter().enumerate() {
        let p = format!("model.layers.{i}");
        for key in [
            format!("{p}.self_attn.q_proj.weight"),
            format!("{p}.self_attn.k_proj.weight"),
            format!("{p}.self_attn.v_proj.weight"),
            format!("{p}.self_attn.o_proj.weight"),
            format!("{p}.mlp.gate_proj.weight"),
            format!("{p}.mlp.up_proj.weight"),
            format!("{p}.mlp.down_proj.weight"),
        ] {
            let w = model.linear_weight(&key)?;
            let q = crate::quantization::quantize_nf4(w, compute_dtype, block_size, double_quant)?;
            nf4.insert(key, Arc::new(q));
        }
    }
    out.nf4 = nf4;
    out.compute_dtype = Some(compute_dtype.to_string());
    Ok(out)
}
