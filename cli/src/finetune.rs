//! `telvax finetune`: native LoRA / QLoRA SFT on CPU tiny models (RFC 0053, #628).
//!
//! Real 3B weights and CUDA execution are deferred to the GPU validation host (RFC 0049, #630).

use std::collections::BTreeMap;

use telvax_runtime::Value;
use telvax_runtime::checkpoint::{self, State};
use telvax_runtime::data;
use telvax_runtime::lora::{self, LoraOptions, LoraTrainer};
use telvax_runtime::optim::{AdamW, CosineSchedule};
use telvax_runtime::transformer;

const USAGE: &str = "\
usage:
  telvax finetune --base <dir> --data <jsonl> [--lora r=16,alpha=32,dropout=0.05]
                  [--quantize nf4] [--targets q_proj,v_proj] [--epochs 2] [--lr 2e-4]
                  [--batch-size 4] [--grad-accum 4] [--max-seq-len 512] [--seed 0]
                  [--resume <checkpoint-dir>] [--out <dir>]
                                                            native LoRA/QLoRA SFT on CPU";

struct Options {
    base: String,
    data: String,
    r: usize,
    alpha: f64,
    dropout: f64,
    use_rslora: bool,
    quantize_nf4: bool,
    targets: Option<Vec<String>>,
    epochs: usize,
    lr: f64,
    batch_size: usize,
    grad_accum: usize,
    max_seq_len: usize,
    seed: i64,
    out: String,
    resume: Option<String>,
}

fn parse_lora(s: &str) -> Result<(usize, f64, f64, bool), String> {
    let mut r = 16;
    let mut alpha = 32.0;
    let mut dropout = 0.05;
    let mut use_rslora = false;
    for part in s.split(',') {
        let (k, v) = part
            .split_once('=')
            .ok_or_else(|| format!("--lora entry `{part}` must be k=v"))?;
        match k {
            "r" => {
                r = v
                    .parse()
                    .map_err(|_| format!("--lora r needs an integer, found `{v}`"))?
            }
            "alpha" => {
                alpha = v
                    .parse()
                    .map_err(|_| format!("--lora alpha needs a float, found `{v}`"))?
            }
            "dropout" => {
                dropout = v
                    .parse()
                    .map_err(|_| format!("--lora dropout needs a float, found `{v}`"))?
            }
            "use_rslora" => {
                use_rslora = v
                    .parse()
                    .map_err(|_| format!("--lora use_rslora needs a bool, found `{v}`"))?
            }
            other => return Err(format!("unknown --lora key `{other}`")),
        }
    }
    Ok((r, alpha, dropout, use_rslora))
}

fn parse(args: &[&str]) -> Result<Options, String> {
    let mut opts = Options {
        base: String::new(),
        data: String::new(),
        r: 16,
        alpha: 32.0,
        dropout: 0.05,
        use_rslora: false,
        quantize_nf4: false,
        targets: None,
        epochs: 2,
        lr: 2e-4,
        batch_size: 4,
        grad_accum: 4,
        max_seq_len: 512,
        seed: 0,
        out: String::new(),
        resume: None,
    };
    let mut it = args.iter().copied();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag {
            "--base" => opts.base = value.into(),
            "--data" => opts.data = value.into(),
            "--lora" => {
                let (r, alpha, dropout, rs) = parse_lora(value)?;
                opts.r = r;
                opts.alpha = alpha;
                opts.dropout = dropout;
                opts.use_rslora = rs;
            }
            "--quantize" if value == "nf4" => opts.quantize_nf4 = true,
            "--targets" => {
                opts.targets = Some(value.split(',').map(str::to_string).collect());
            }
            "--epochs" => opts.epochs = value.parse().map_err(|_| "--epochs needs an integer")?,
            "--lr" => opts.lr = value.parse().map_err(|_| "--lr needs a float")?,
            "--batch-size" => {
                opts.batch_size = value.parse().map_err(|_| "--batch-size needs an integer")?
            }
            "--grad-accum" => {
                opts.grad_accum = value.parse().map_err(|_| "--grad-accum needs an integer")?
            }
            "--max-seq-len" => {
                opts.max_seq_len = value
                    .parse()
                    .map_err(|_| "--max-seq-len needs an integer")?
            }
            "--seed" => opts.seed = value.parse().map_err(|_| "--seed needs an integer")?,
            "--out" => opts.out = value.into(),
            "--resume" => opts.resume = Some(value.into()),
            other => return Err(format!("unknown option `{other}`\n{USAGE}")),
        }
    }
    if opts.base.is_empty() || opts.data.is_empty() || opts.out.is_empty() {
        return Err(format!("--base, --data and --out are required\n{USAGE}"));
    }
    Ok(opts)
}

fn fmt_lr(x: f64) -> String {
    format!("{x:.9}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

pub fn run(args: &[&str]) -> Result<(), String> {
    let opts = parse(args)?;
    let started = std::time::Instant::now();
    let tok_path = std::path::Path::new(&opts.base).join("tokenizer.json");
    let Value::Native(telvax_runtime::Native::Tokenizer(tok)) =
        transformer::tokenizer_value(&tok_path.to_string_lossy())?
    else {
        return Err("cannot load tokenizer".into());
    };
    let ds = data::load_jsonl(&opts.data)?;
    let enc = data::encode_sft(&ds, &tok, opts.max_seq_len, true)?;
    let mut base = transformer::load_from_dir(&opts.base, false)?;
    if opts.quantize_nf4 {
        base = transformer::quantize_model_nf4(&base, "bf16", 64, true)?;
    }
    let targets = opts.targets.unwrap_or_else(|| {
        lora::DEFAULT_TARGETS
            .iter()
            .map(|s| s.to_string())
            .collect()
    });
    let lopts = LoraOptions::new(opts.r, opts.alpha, opts.dropout, targets, opts.use_rslora)?;
    let mut model = lora::wrap(base, lopts, opts.seed)?;
    let total_steps = opts.epochs * ((enc.len() + opts.batch_size - 1) / opts.batch_size)
        / opts.grad_accum.max(1);
    let adam = AdamW::new(opts.lr, 0.9, 0.95, 1e-8, 0.0, 1.0, true)?;
    let schedule = CosineSchedule::new(total_steps.max(1), 0.0, total_steps.max(1) / 10, opts.lr)?;
    let mut trainer = LoraTrainer::new(adam, Some(schedule), opts.grad_accum, opts.seed)?;
    let mut start_epoch = 0_usize;
    if let Some(dir) = &opts.resume {
        let state = checkpoint::load(dir)?;
        model.load_adapter_tensors(&state.params)?;
        trainer.opt = state.to_adamw()?;
        trainer.schedule = state.schedule.clone();
        trainer.rng = telvax_runtime::GeneratorVal::from_state(
            state
                .rng
                .ok_or_else(|| "checkpoint has no RNG state".to_string())?,
        );
        trainer.step = state.step;
        start_epoch = state.epoch.max(0) as usize;
    }
    let mut last_loss = 0.0_f64;
    for epoch in start_epoch..opts.epochs {
        let bs = data::batches(
            &enc,
            opts.batch_size,
            enc.pad_token_id,
            true,
            opts.seed + epoch as i64,
        )?;
        for b in &bs {
            if let Some(loss) = trainer
                .micro_batch(&mut model, b, 1.0)
                .map_err(|e| e.message)?
            {
                last_loss = loss;
            }
        }
    }
    std::fs::create_dir_all(&opts.out).map_err(|e| format!("cannot create `{}`: {e}", opts.out))?;
    lora::save_adapter(&model, &opts.out)?;
    let ckpt_dir = std::path::Path::new(&opts.out).join("checkpoint");
    let mut meta = BTreeMap::new();
    meta.insert(
        "command".into(),
        format!("telvax finetune --base {} --data {}", opts.base, opts.data),
    );
    meta.insert(
        "quantize".into(),
        if opts.quantize_nf4 { "nf4" } else { "bf16" }.into(),
    );
    meta.insert("final_loss".into(), format!("{last_loss:.9}"));
    let state = State::new(
        model.adapter_tensors(),
        Some(&trainer.opt),
        trainer.schedule.as_ref(),
        Some(&trainer.rng),
        trainer.step,
        opts.epochs as i64,
        opts.seed,
        meta,
        None,
    );
    checkpoint::save(&ckpt_dir.to_string_lossy(), &state, true)?;
    let elapsed = started.elapsed().as_secs_f64();
    let rss_kb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|x| x.parse::<usize>().ok())
        })
        .unwrap_or(0);
    let report = serde_json::json!({
        "command": format!("telvax finetune --base {} --data {} --lora r={},alpha={},dropout={}",
            opts.base, opts.data, opts.r, fmt_lr(opts.alpha), fmt_lr(opts.dropout)),
        "steps": trainer.step,
        "epochs": opts.epochs,
        "resumed": opts.resume.is_some(),
        "final_loss": last_loss,
        "lr": opts.lr,
        "quantize": if opts.quantize_nf4 { "nf4" } else { "bf16" },
        "elapsed_s": elapsed,
        "ms_per_step": 1000.0 * elapsed / trainer.step.max(1) as f64,
        "peak_rss_kb": rss_kb,
        "model_sha256": checkpoint::sha256_file(std::path::Path::new(&opts.base).join("config.json").as_path())?,
        "data_sha256": checkpoint::sha256_file(std::path::Path::new(&opts.data))?,
        "out": opts.out,
    });
    std::fs::write(
        std::path::Path::new(&opts.out).join("train_report.json"),
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("cannot write train_report.json: {e}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}
