//! Native decoder-only Transformer configuration (RFC 0052, #626 / #627).
//!
//! `Config` reads a Hugging Face `config.json` (Qwen2 / Llama) and validates the geometry that
//! the forward equations need. Weights stay in their file dtype; compute uses the RFC 0048
//! `f32` accumulation contract (or `f64` for `f64` inputs).

use std::sync::Arc;

use crate::RuntimeError;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

use serde_json::Value as Json;

use crate::value::Value;

const LOAD_CONFIG: &str = "std.transformer.load_config";
const SUPPORTED_ARCH: &str = "Qwen2ForCausalLM, LlamaForCausalLM";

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
        if self.num_key_value_heads == 0 || self.num_attention_heads % self.num_key_value_heads != 0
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
            None => Value::Native(crate::value::Native::Json(Arc::new(Json::Null))),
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
                Value::Native(crate::value::Native::Json(Arc::new(Json::Object(obj))))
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
