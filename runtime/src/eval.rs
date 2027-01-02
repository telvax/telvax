//! Deterministic evaluation APIs: perplexity, exact match and latency (RFC 0054 §3).

use std::sync::Arc;
#[allow(unused_imports)]
use std::time::Instant;

use serde_json::Value as Json;

use crate::RuntimeError;
use crate::data::{EncodedDataset, batches, masked_nll};
use crate::transformer::{self, CausalLM};
use crate::value::{Native, Value};

const EVAL: &str = "std.eval";

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_new_tokens: i64,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub seed: i64,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 16,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LatencyReport {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub ttft_ms: f64,
    pub tokens_per_s: f64,
    pub warmup: usize,
    pub runs: usize,
    pub total_tokens: usize,
    pub total_seconds: f64,
}

impl LatencyReport {
    /// Compute p50/p95 by linear interpolation on sorted millisecond measurements and
    /// `tokens_per_s = total_tokens / total_seconds`.
    pub fn from_timings(
        timings_ms: &[f64],
        ttft_ms: f64,
        total_tokens: usize,
        total_seconds: f64,
        warmup: usize,
        runs: usize,
    ) -> Self {
        let mut sorted = timings_ms.to_vec();
        sorted.sort_by(f64::total_cmp);
        let pct = |p: f64| -> f64 {
            if sorted.is_empty() {
                return 0.0;
            }
            let rank = p * (sorted.len() - 1) as f64;
            let lo = rank.floor() as usize;
            let hi = rank.ceil() as usize;
            let frac = rank - lo as f64;
            sorted[lo] + frac * (sorted[hi.min(sorted.len() - 1)] - sorted[lo])
        };
        Self {
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            ttft_ms,
            tokens_per_s: if total_seconds > 0.0 {
                total_tokens as f64 / total_seconds
            } else {
                0.0
            },
            warmup,
            runs,
            total_tokens,
            total_seconds,
        }
    }

    pub fn to_json(&self) -> Json {
        serde_json::json!({
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "ttft_ms": self.ttft_ms,
            "tokens_per_s": self.tokens_per_s,
            "warmup": self.warmup,
            "runs": self.runs,
            "total_tokens": self.total_tokens,
            "total_seconds": self.total_seconds,
        })
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, String> {
    Err(msg.into())
}

/// `std.eval.perplexity(model, dataset, batch_size) -> Float`.
pub fn perplexity(
    model: &CausalLM,
    dataset: &EncodedDataset,
    batch_size: usize,
) -> Result<f64, String> {
    let all = batches(dataset, batch_size, dataset.pad_token_id, false, 0)?;
    let v = model.config.vocab_size;
    let mut total_nll = 0.0_f64;
    let mut total_tokens = 0usize;
    for (bi, batch) in all.iter().enumerate() {
        let labels = crate::data::tensor_i64(&batch.labels).map_err(|e| e.message)?;
        let b = batch.input_ids.shape[0];
        let t = batch.input_ids.shape[1];
        let n = &[
            Value::Native(Native::CausalLM(Arc::new(model.clone()))),
            Value::Tensor(Arc::new(batch.input_ids.clone())),
        ];
        let Value::Tuple(pair) = transformer::forward(n).map_err(|e| e.message)? else {
            return err(format!(
                "{EVAL}.perplexity: forward returned an unexpected value"
            ));
        };
        let Value::Tensor(logits) = &pair[0] else {
            return err(format!("{EVAL}.perplexity: forward returned no logits"));
        };
        let lv = logits.to_f32_vec();
        if lv.iter().any(|x| !x.is_finite()) {
            return err(format!(
                "{EVAL}.perplexity: non-finite logits in batch {bi}"
            ));
        }
        let count = labels
            .chunks_exact(t)
            .flat_map(|row| row.iter().skip(1))
            .filter(|&&x| x >= 0)
            .count();
        if count == 0 {
            continue;
        }
        let nll = masked_nll(&lv, &labels, b, t, v)?;
        total_nll += nll * count as f64;
        total_tokens += count;
    }
    if total_tokens == 0 {
        return err(format!(
            "{EVAL}.perplexity: no supervised tokens in dataset"
        ));
    }
    Ok((total_nll / total_tokens as f64).exp())
}

/// Documented normalization: collapse whitespace runs and lowercase.
pub fn normalize_match(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
fn generate_one(
    model: &CausalLM,
    tok: &crate::onnx::TokenizerVal,
    prompt: &str,
    opts: &GenerateOptions,
) -> Result<String, String> {
    let mut args = vec![
        Value::Native(Native::CausalLM(Arc::new(model.clone()))),
        Value::Native(Native::Tokenizer(Arc::new(crate::onnx::TokenizerVal(
            tok.0.clone(),
        )))),
        Value::str(prompt),
        Value::Int(opts.max_new_tokens),
        Value::Float(opts.temperature),
        Value::Float(opts.top_p),
        Value::Int(opts.top_k),
        Value::Int(opts.seed),
    ];
    if opts.temperature == 1.0 && opts.top_p == 1.0 && opts.top_k == 0 {
        args.truncate(4);
    }
    match transformer::generate(&args) {
        Ok(Value::Str(s)) => Ok(s.to_string()),
        Ok(_) => err(format!("{EVAL}.exact_match: generate returned no text")),
        Err(e) => Err(e.message),
    }
}

/// `std.eval.exact_match`: fraction of normalized generated texts equal to references.
#[cfg(not(any(feature = "onnx", feature = "onnx-dynamic")))]
pub fn exact_match(
    _model: &CausalLM,
    _tok: &crate::onnx::TokenizerVal,
    _prompts: &[String],
    _references: &[String],
    _opts: &GenerateOptions,
) -> Result<f64, String> {
    Err("std.eval.exact_match needs the telvax-onnx build".into())
}

#[cfg(not(any(feature = "onnx", feature = "onnx-dynamic")))]
pub fn latency(
    _model: &CausalLM,
    _tok: &crate::onnx::TokenizerVal,
    _prompts: &[String],
    _opts: &GenerateOptions,
    _warmup: usize,
    _runs: usize,
) -> Result<LatencyReport, String> {
    Err("std.eval.latency needs the telvax-onnx build".into())
}

#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
pub fn exact_match(
    model: &CausalLM,
    tok: &crate::onnx::TokenizerVal,
    prompts: &[String],
    references: &[String],
    opts: &GenerateOptions,
) -> Result<f64, String> {
    if prompts.len() != references.len() {
        return err(format!(
            "{EVAL}.exact_match: {} prompts but {} references",
            prompts.len(),
            references.len()
        ));
    }
    if prompts.is_empty() {
        return err(format!("{EVAL}.exact_match: no prompts"));
    }
    let mut hits = 0usize;
    for (p, r) in prompts.iter().zip(references) {
        let got = generate_one(model, tok, p, opts)?;
        if normalize_match(&got) == normalize_match(r) {
            hits += 1;
        }
    }
    Ok(hits as f64 / prompts.len() as f64)
}

/// `std.eval.latency`: p50/p95 per-request latency, median TTFT and generated tokens/s.
#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
pub fn latency(
    model: &CausalLM,
    tok: &crate::onnx::TokenizerVal,
    prompts: &[String],
    opts: &GenerateOptions,
    warmup: usize,
    runs: usize,
) -> Result<LatencyReport, String> {
    if prompts.is_empty() || runs == 0 {
        return err(format!("{EVAL}.latency: prompts and runs must be positive"));
    }
    let one = GenerateOptions {
        max_new_tokens: 1,
        ..opts.clone()
    };
    for _ in 0..warmup {
        generate_one(model, tok, &prompts[0], opts)?;
        generate_one(model, tok, &prompts[0], &one)?;
    }
    let mut timings = Vec::with_capacity(runs);
    let mut ttfts = Vec::with_capacity(runs);
    let mut total_tokens = 0usize;
    let started = Instant::now();
    for i in 0..runs {
        let prompt = &prompts[i % prompts.len()];
        let t0 = Instant::now();
        let out = generate_one(model, tok, prompt, opts)?;
        timings.push(t0.elapsed().as_secs_f64() * 1000.0);
        let t1 = Instant::now();
        generate_one(model, tok, prompt, &one)?;
        ttfts.push(t1.elapsed().as_secs_f64() * 1000.0);
        total_tokens += tok
            .0
            .encode(&*out, false)
            .map(|e| e.get_ids().len())
            .unwrap_or(0);
    }
    let total_seconds = started.elapsed().as_secs_f64();
    ttfts.sort_by(f64::total_cmp);
    let ttft_ms = ttfts[ttfts.len() / 2];
    Ok(LatencyReport::from_timings(
        &timings,
        ttft_ms,
        total_tokens,
        total_seconds,
        warmup,
        runs,
    ))
}

pub(crate) fn report_method(
    r: &LatencyReport,
    name: &str,
    args: &[Value],
) -> Result<Value, crate::RuntimeError> {
    if !args.is_empty() {
        return Err(crate::RuntimeError::new(format!(
            "LatencyReport.{name} takes no arguments"
        )));
    }
    Ok(match name {
        "p50_ms" => Value::Float(r.p50_ms),
        "p95_ms" => Value::Float(r.p95_ms),
        "ttft_ms" => Value::Float(r.ttft_ms),
        "tokens_per_s" => Value::Float(r.tokens_per_s),
        "warmup" => Value::Int(r.warmup as i64),
        "runs" => Value::Int(r.runs as i64),
        "to_json" => Value::Native(Native::Json(Arc::new(r.to_json()))),
        other => {
            return Err(crate::RuntimeError::new(format!(
                "LatencyReport has no method `{other}`"
            )));
        }
    })
}

fn want_options(v: &Value) -> Result<GenerateOptions, crate::RuntimeError> {
    let Value::Map(m) = v else {
        return Err(crate::RuntimeError::new(format!(
            "{EVAL}: generate_opts must be a Map"
        )));
    };
    let mut o = GenerateOptions::default();
    for (k, val) in m.entries() {
        let crate::MapKey::Str(key) = k else { continue };
        match (&*key, &val) {
            ("max_new_tokens", Value::Int(i)) => o.max_new_tokens = *i,
            ("temperature", Value::Float(f)) => o.temperature = *f,
            ("temperature", Value::Int(i)) => o.temperature = *i as f64,
            ("top_p", Value::Float(f)) => o.top_p = *f,
            ("top_p", Value::Int(i)) => o.top_p = *i as f64,
            ("top_k", Value::Int(i)) => o.top_k = *i,
            ("seed", Value::Int(i)) => o.seed = *i,
            _ => {}
        }
    }
    Ok(o)
}

pub(crate) fn perplexity_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 3 {
        return Err(RuntimeError::new(format!(
            "{EVAL}.perplexity: expected 3 arguments"
        )));
    }
    let Value::Native(Native::CausalLM(m)) = &args[0] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.perplexity: expected CausalLM"
        )));
    };
    let Value::Native(Native::EncodedDataset(d)) = &args[1] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.perplexity: expected EncodedDataset"
        )));
    };
    let bs = match &args[2] {
        Value::Int(i) if *i > 0 => *i as usize,
        _ => {
            return Err(RuntimeError::new(format!(
                "{EVAL}.perplexity: batch_size must be positive"
            )));
        }
    };
    match perplexity(m, d, bs) {
        Ok(v) => Ok(Value::Ok(Box::new(Value::Float(v)))),
        Err(e) => Ok(Value::Err(Box::new(Value::str(e)))),
    }
}

pub(crate) fn exact_match_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(4..=6).contains(&args.len()) {
        return Err(RuntimeError::new(format!(
            "{EVAL}.exact_match: expected 4 to 6 arguments"
        )));
    }
    let Value::Native(Native::CausalLM(m)) = &args[0] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.exact_match: expected CausalLM"
        )));
    };
    let Value::Native(Native::Tokenizer(tok)) = &args[1] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.exact_match: expected Tokenizer"
        )));
    };
    let texts = |v: &Value| -> Result<Vec<String>, RuntimeError> {
        let Value::Vec(vec) = v else {
            return Err(RuntimeError::new(format!(
                "{EVAL}.exact_match: expected List[Text]"
            )));
        };
        vec.snapshot()
            .iter()
            .map(|x| match x {
                Value::Str(s) => Ok(s.to_string()),
                _ => Err(RuntimeError::new(format!(
                    "{EVAL}.exact_match: expected List[Text]"
                ))),
            })
            .collect()
    };
    let prompts = texts(&args[2])?;
    let refs = texts(&args[3])?;
    let mut opts = want_options(&args[4])?;
    if let Some(Value::Int(seed)) = args.get(5) {
        opts.seed = *seed;
    }
    match exact_match(m, tok, &prompts, &refs, &opts) {
        Ok(v) => Ok(Value::Ok(Box::new(Value::Float(v)))),
        Err(e) => Ok(Value::Err(Box::new(Value::str(e)))),
    }
}

pub(crate) fn latency_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(4..=6).contains(&args.len()) {
        return Err(RuntimeError::new(format!(
            "{EVAL}.latency: expected 4 to 6 arguments"
        )));
    }
    let Value::Native(Native::CausalLM(m)) = &args[0] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.latency: expected CausalLM"
        )));
    };
    let Value::Native(Native::Tokenizer(tok)) = &args[1] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.latency: expected Tokenizer"
        )));
    };
    let Value::Vec(pv) = &args[2] else {
        return Err(RuntimeError::new(format!(
            "{EVAL}.latency: prompts must be List[Text]"
        )));
    };
    let prompts: Vec<String> = pv
        .snapshot()
        .iter()
        .map(|x| match x {
            Value::Str(s) => Ok(s.to_string()),
            _ => Err(RuntimeError::new(format!(
                "{EVAL}.latency: prompts must be List[Text]"
            ))),
        })
        .collect::<Result<_, _>>()?;
    let opts = want_options(&args[3])?;
    let warmup = match args.get(4) {
        None => 3,
        Some(Value::Int(i)) if *i >= 0 => *i as usize,
        _ => {
            return Err(RuntimeError::new(format!(
                "{EVAL}.latency: warmup must be non-negative Int"
            )));
        }
    };
    let runs = match args.get(5) {
        None => 20,
        Some(Value::Int(i)) if *i > 0 => *i as usize,
        _ => {
            return Err(RuntimeError::new(format!(
                "{EVAL}.latency: runs must be positive Int"
            )));
        }
    };
    match latency(m, tok, &prompts, &opts, warmup, runs) {
        Ok(r) => Ok(Value::Ok(Box::new(Value::Native(Native::LatencyReport(
            Arc::new(r),
        ))))),
        Err(e) => Ok(Value::Err(Box::new(Value::str(e)))),
    }
}

/// Perplexity of a LoRA-wrapped model (with dropout disabled) over an encoded dataset.
pub fn perplexity_lora(
    model: &crate::lora::LoRAModel,
    dataset: &EncodedDataset,
    batch_size: usize,
) -> Result<f64, String> {
    let all = batches(dataset, batch_size, dataset.pad_token_id, false, 0)?;
    let v = model.base.config.vocab_size;
    let mut total_nll = 0.0_f64;
    let mut total_tokens = 0usize;
    for (bi, batch) in all.iter().enumerate() {
        let ids = crate::data::tensor_i64(&batch.input_ids).map_err(|e| e.message)?;
        let labels = crate::data::tensor_i64(&batch.labels).map_err(|e| e.message)?;
        let (b, t) = (batch.input_ids.shape[0], batch.input_ids.shape[1]);
        let logits = model
            .logits(&ids, b, t)
            .map_err(|e| e.message)?
            .to_f32_vec();
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "{EVAL}.perplexity: non-finite logits in batch {bi}"
            ));
        }
        let count = labels
            .chunks_exact(t)
            .flat_map(|row| row.iter().skip(1))
            .filter(|&&x| x >= 0)
            .count();
        if count == 0 {
            continue;
        }
        total_nll += masked_nll(&logits, &labels, b, t, v)? * count as f64;
        total_tokens += count;
    }
    if total_tokens == 0 {
        return Err(format!(
            "{EVAL}.perplexity: no supervised tokens in dataset"
        ));
    }
    Ok((total_nll / total_tokens as f64).exp())
}
