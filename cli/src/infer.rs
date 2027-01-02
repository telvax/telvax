//! `telvax infer` and `telvax chat`: local decoder-only inference on CPU (RFC 0052, #627).

use std::io::{self, BufRead, Write};

use telvax_runtime::transformer;

const USAGE: &str = "\
usage:
  telvax infer <dir> --prompt <text> [--max-new-tokens N] [--temperature F] [--top-p F] [--top-k K] [--seed N]
  telvax chat <dir> [--max-new-tokens N] [--temperature F] [--top-p F] [--top-k K] [--seed N]
                                                            local HF Qwen2/Llama decoding (CPU)";

struct Options {
    dir: String,
    prompt: Option<String>,
    max_new_tokens: i64,
    temperature: f64,
    top_p: f64,
    top_k: i64,
    seed: i64,
}

fn parse(args: &[&str], need_prompt: bool) -> Result<Options, String> {
    let mut iter = args.iter().copied();
    let Some(dir) = iter.next() else {
        return Err(USAGE.to_string());
    };
    if dir.starts_with('-') {
        return Err(USAGE.to_string());
    }
    let mut opts = Options {
        dir: dir.to_string(),
        prompt: None,
        max_new_tokens: 32,
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        seed: 0,
    };
    while let Some(flag) = iter.next() {
        let value = iter
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag {
            "--prompt" => opts.prompt = Some(value.to_string()),
            "--max-new-tokens" => {
                opts.max_new_tokens = value
                    .parse()
                    .map_err(|_| format!("--max-new-tokens needs an integer, found `{value}`"))?;
            }
            "--temperature" => {
                opts.temperature = value
                    .parse()
                    .map_err(|_| format!("--temperature needs a float, found `{value}`"))?;
            }
            "--top-p" => {
                opts.top_p = value
                    .parse()
                    .map_err(|_| format!("--top-p needs a float, found `{value}`"))?;
            }
            "--top-k" => {
                opts.top_k = value
                    .parse()
                    .map_err(|_| format!("--top-k needs an integer, found `{value}`"))?;
            }
            "--seed" => {
                opts.seed = value
                    .parse()
                    .map_err(|_| format!("--seed needs an integer, found `{value}`"))?;
            }
            other => return Err(format!("unknown option `{other}`\n{USAGE}")),
        }
    }
    if need_prompt && opts.prompt.is_none() {
        return Err(format!("--prompt is required\n{USAGE}"));
    }
    Ok(opts)
}

fn run(opts: &Options, prompt: &str) -> Result<String, String> {
    transformer::infer(
        &opts.dir,
        prompt,
        opts.max_new_tokens,
        opts.temperature,
        opts.top_p,
        opts.top_k,
        opts.seed,
    )
}

pub fn infer(args: &[&str]) -> Result<(), String> {
    let opts = parse(args, true)?;
    let out = run(&opts, opts.prompt.as_deref().unwrap())?;
    println!("{out}");
    Ok(())
}

pub fn chat(args: &[&str]) -> Result<(), String> {
    let opts = parse(args, false)?;
    // Load once so config/weight errors are reported before the interactive loop starts.
    transformer::load_from_dir(&opts.dir, false)?;
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    println!("telvax chat: type a message, blank line or Ctrl-D to quit");
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("cannot read stdin: {e}"))?;
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        let out = run(&opts, line)?;
        writeln!(stdout, "{out}").map_err(|e| format!("cannot write stdout: {e}"))?;
        stdout
            .flush()
            .map_err(|e| format!("cannot flush stdout: {e}"))?;
    }
    Ok(())
}
