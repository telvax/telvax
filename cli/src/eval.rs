//! `telvax eval`: deterministic perplexity, exact match and latency report (RFC 0054, #629).

use telvax_runtime::Value;
use telvax_runtime::checkpoint;
use telvax_runtime::data;
use telvax_runtime::eval::{self, GenerateOptions};
use telvax_runtime::lora::{self, LoraOptions};
use telvax_runtime::transformer;

const USAGE: &str = "\
usage:
  telvax eval --base <dir> [--adapter <dir>] --data <eval.jsonl> [--batch-size 4]
              [--seed 0] [--warmup 1] [--runs 3] [--quantize nf4] [--out <report.json>]
                                                            deterministic LLM evaluation";

struct Options {
    base: String,
    adapter: Option<String>,
    data: String,
    batch_size: usize,
    seed: i64,
    warmup: usize,
    runs: usize,
    quantize_nf4: bool,
    out: Option<String>,
}

fn parse(args: &[&str]) -> Result<Options, String> {
    let mut opts = Options {
        base: String::new(),
        adapter: None,
        data: String::new(),
        batch_size: 4,
        seed: 0,
        warmup: 1,
        runs: 3,
        quantize_nf4: false,
        out: None,
    };
    let mut it = args.iter().copied();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag {
            "--base" => opts.base = value.into(),
            "--adapter" => opts.adapter = Some(value.into()),
            "--data" => opts.data = value.into(),
            "--batch-size" => {
                opts.batch_size = value.parse().map_err(|_| "--batch-size needs an integer")?
            }
            "--seed" => opts.seed = value.parse().map_err(|_| "--seed needs an integer")?,
            "--warmup" => opts.warmup = value.parse().map_err(|_| "--warmup needs an integer")?,
            "--runs" => opts.runs = value.parse().map_err(|_| "--runs needs an integer")?,
            "--quantize" if value == "nf4" => opts.quantize_nf4 = true,
            "--out" => opts.out = Some(value.into()),
            other => return Err(format!("unknown option `{other}`\n{USAGE}")),
        }
    }
    if opts.base.is_empty() || opts.data.is_empty() {
        return Err(format!("--base and --data are required\n{USAGE}"));
    }
    Ok(opts)
}

pub fn run(args: &[&str]) -> Result<(), String> {
    let opts = parse(args)?;
    let tok_path = std::path::Path::new(&opts.base).join("tokenizer.json");
    let Value::Native(telvax_runtime::Native::Tokenizer(tok)) =
        transformer::tokenizer_value(&tok_path.to_string_lossy())?
    else {
        return Err("cannot load tokenizer".into());
    };
    let ds = data::load_jsonl(&opts.data)?;
    let enc = data::encode_sft(&ds, &tok, 512, true)?;
    let mut base = transformer::load_from_dir(&opts.base, false)?;
    if opts.quantize_nf4 {
        base = transformer::quantize_model_nf4(&base, "bf16", 64, true)?;
    }
    let (ppl, eval_model) = match &opts.adapter {
        None => (
            eval::perplexity(&base, &enc, opts.batch_size)?,
            base.clone(),
        ),
        Some(dir) => {
            let cfg: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(std::path::Path::new(dir).join("adapter_config.json"))
                    .map_err(|e| format!("cannot read adapter_config.json: {e}"))?,
            )
            .map_err(|e| format!("invalid adapter_config.json: {e}"))?;
            let targets = cfg["target_modules"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_else(|| {
                    lora::DEFAULT_TARGETS
                        .iter()
                        .map(|s| s.to_string())
                        .collect()
                });
            let ropts = LoraOptions::new(
                cfg["r"].as_u64().unwrap_or(16) as usize,
                cfg["lora_alpha"].as_f64().unwrap_or(32.0),
                cfg["lora_dropout"].as_f64().unwrap_or(0.0),
                targets,
                cfg["use_rslora"].as_bool().unwrap_or(false),
            )?;
            let mut wrapped = lora::wrap(base.clone(), ropts, opts.seed)?;
            lora::load_adapter(&mut wrapped, dir)?;
            let p = eval::perplexity_lora(&wrapped, &enc, opts.batch_size)?;
            (p, lora::merged_eval_model(&wrapped)?)
        }
    };
    let prompts: Vec<String> = ds.records.iter().map(|r| r.prompt.clone()).collect();
    let references: Vec<String> = ds.records.iter().map(|r| r.completion.clone()).collect();
    let gopts = GenerateOptions {
        max_new_tokens: 16,
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        seed: opts.seed,
    };
    let em = eval::exact_match(&eval_model, &tok, &prompts, &references, &gopts)?;
    let latency = eval::latency(&eval_model, &tok, &prompts, &gopts, opts.warmup, opts.runs)?;
    let model_sha256 = checkpoint::sha256_file(
        std::path::Path::new(&opts.base)
            .join("config.json")
            .as_path(),
    )?;
    let data_sha256 = checkpoint::sha256_file(std::path::Path::new(&opts.data))?;
    let report = serde_json::json!({
        "command": format!("telvax eval --base {} --data {}", opts.base, opts.data),
        "base": opts.base,
        "adapter": opts.adapter,
        "data": opts.data,
        "batch_size": opts.batch_size,
        "seed": opts.seed,
        "perplexity": ppl,
        "exact_match": em,
        "latency": latency.to_json(),
        "model_sha256": model_sha256,
        "data_sha256": data_sha256,
    });
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(out) = &opts.out {
        std::fs::write(out, &text).map_err(|e| format!("cannot write `{out}`: {e}"))?;
    }
    println!("{text}");
    Ok(())
}
