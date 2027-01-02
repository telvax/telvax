#![cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
//! RFC 0054 / #629: CLI `telvax finetune` / `telvax eval` and `benchmarks/llm-3b/` CPU dry run.
//! Tiny synthetic Qwen2 fixture, no GPU, no 3B weights, no Python/PyTorch in the training path.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const TELVAX: &str = env!("CARGO_BIN_EXE_telvax");
const C: usize = 32;
const V: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const D: usize = 8;
const I: usize = 64;

const TRAIN_JSONL: &str = r#"{"prompt": "hello", "completion": "world"}
{"prompt": "hello world", "completion": "telvax"}
{"prompt": "telvax", "completion": "good morning"}
{"prompt": "good", "completion": "morning"}
{"prompt": "world hello", "completion": "telvax good"}
{"prompt": "morning", "completion": "hello world"}
{"prompt": "hello telvax", "completion": "good world"}
{"prompt": "good morning", "completion": "hello telvax"}
"#;

const EVAL_JSONL: &str = r#"{"prompt": "hello", "completion": "telvax"}
{"prompt": "telvax", "completion": "world"}
{"prompt": "world", "completion": "good morning"}
{"prompt": "good", "completion": "telvax hello"}
"#;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "telvax-cli-llm-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(TELVAX).args(args).output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*seed >> 33) as f64) / ((1u64 << 31) as f64) * 0.4 - 0.2) as f32
}

fn write_fixture(dir: &Path, bf16: bool) {
    let config = serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": C, "num_hidden_layers": 2, "num_attention_heads": H,
        "num_key_value_heads": HKV, "intermediate_size": I, "vocab_size": V,
        "head_dim": D, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        "max_position_embeddings": 128, "tie_word_embeddings": true, "eos_token_id": 2
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut vocab = serde_json::Map::new();
    let mut special = Vec::new();
    for id in 0..V {
        let tok = if id == 2 {
            "<|endoftext|>".to_string()
        } else if id == 3 {
            "▁hello".into()
        } else if id == 4 {
            "▁world".into()
        } else if id == 5 {
            "▁telvax".into()
        } else if id == 6 {
            "▁good".into()
        } else if id == 7 {
            "▁morning".into()
        } else {
            format!("▁w{id}")
        };
        if id == 2 {
            special.push(serde_json::json!({
                "id": 2, "content": "<|endoftext|>", "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true
            }));
        }
        vocab.insert(tok, serde_json::json!(id));
    }
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": special,
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "post_processor": null,
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "▁w0",
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": []
        }
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut add = |name: &str, shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
        tensors.insert(name.to_string(), (shape, vals));
    };
    add("model.embed_tokens.weight", vec![V, C]);
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        add(&format!("{p}.input_layernorm.weight"), vec![C]);
        add(&format!("{p}.self_attn.q_proj.weight"), vec![H * D, C]);
        add(&format!("{p}.self_attn.k_proj.weight"), vec![HKV * D, C]);
        add(&format!("{p}.self_attn.v_proj.weight"), vec![HKV * D, C]);
        add(&format!("{p}.self_attn.o_proj.weight"), vec![C, H * D]);
        add(&format!("{p}.post_attention_layernorm.weight"), vec![C]);
        add(&format!("{p}.mlp.gate_proj.weight"), vec![I, C]);
        add(&format!("{p}.mlp.up_proj.weight"), vec![I, C]);
        add(&format!("{p}.mlp.down_proj.weight"), vec![C, I]);
    }
    add("model.norm.weight", vec![C]);

    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, (shape, vals)) in &tensors {
        let begin = body.len();
        for &x in vals {
            if bf16 {
                body.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            } else {
                body.extend_from_slice(&x.to_le_bytes());
            }
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": if bf16 { "BF16" } else { "F32" },
                "shape": shape,
                "data_offsets": [begin, body.len()]
            }),
        );
    }
    let mut head = serde_json::Value::Object(header).to_string().into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut st = (head.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(&head);
    st.extend_from_slice(&body);
    std::fs::write(dir.join("model.safetensors"), st).unwrap();
}

fn sha256(path: &Path) -> String {
    let out = Command::new("sha256sum").arg(path).output().unwrap();
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .trim_start_matches('\\')
        .to_string()
}

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn finetune_and_eval_and_benchmark_dry_run_on_tiny_cpu_fixture() {
    let dir = temp_dir("dryrun");
    let base_f32 = dir.join("base-f32");
    let base_bf16 = dir.join("base-bf16");
    std::fs::create_dir_all(&base_f32).unwrap();
    std::fs::create_dir_all(&base_bf16).unwrap();
    write_fixture(&base_f32, false);
    write_fixture(&base_bf16, true);
    let train = dir.join("train.jsonl");
    let eval = dir.join("eval.jsonl");
    std::fs::write(&train, TRAIN_JSONL).unwrap();
    std::fs::write(&eval, EVAL_JSONL).unwrap();
    let results = dir.join("results");
    std::fs::create_dir_all(&results).unwrap();
    let validator =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../benchmarks/llm-3b/validate_results.py");

    // Arm 1: base (eval only).
    let (ok, out, err) = run(&[
        "eval",
        "--base",
        base_f32.to_str().unwrap(),
        "--data",
        eval.to_str().unwrap(),
        "--batch-size",
        "2",
        "--warmup",
        "1",
        "--runs",
        "2",
        "--out",
        results.join("base.json").to_str().unwrap(),
    ]);
    assert!(ok, "base eval failed: {err}\n{out}");
    let base_report = json(&results.join("base.json"));
    assert!(base_report["perplexity"].as_f64().unwrap() > 1.0);
    assert_eq!(base_report["data_sha256"], sha256(&eval));

    // Arm 2: LoRA BF16.
    let lora_out = dir.join("lora-bf16");
    let (ok, out, err) = run(&[
        "finetune",
        "--base",
        base_bf16.to_str().unwrap(),
        "--data",
        train.to_str().unwrap(),
        "--lora",
        "r=4,alpha=8,dropout=0.0",
        "--targets",
        "q_proj,v_proj",
        "--epochs",
        "1",
        "--lr",
        "0.02",
        "--batch-size",
        "2",
        "--grad-accum",
        "2",
        "--max-seq-len",
        "32",
        "--seed",
        "0",
        "--out",
        lora_out.to_str().unwrap(),
    ]);
    assert!(ok, "lora finetune failed: {err}\n{out}");
    assert!(lora_out.join("adapter_model.safetensors").exists());
    assert!(lora_out.join("adapter_config.json").exists());
    assert!(lora_out.join("checkpoint/checkpoint.json").exists());
    assert!(
        json(&lora_out.join("train_report.json"))["steps"]
            .as_i64()
            .unwrap()
            >= 1
    );
    let (ok, out, err) = run(&[
        "eval",
        "--base",
        base_bf16.to_str().unwrap(),
        "--adapter",
        lora_out.to_str().unwrap(),
        "--data",
        eval.to_str().unwrap(),
        "--batch-size",
        "2",
        "--warmup",
        "1",
        "--runs",
        "2",
        "--out",
        results.join("lora-bf16.json").to_str().unwrap(),
    ]);
    assert!(ok, "lora eval failed: {err}\n{out}");
    assert!(
        json(&results.join("lora-bf16.json"))["perplexity"]
            .as_f64()
            .unwrap()
            > 1.0
    );

    // Arm 3: QLoRA NF4.
    let qlora_out = dir.join("qlora-nf4");
    let (ok, out, err) = run(&[
        "finetune",
        "--base",
        base_bf16.to_str().unwrap(),
        "--data",
        train.to_str().unwrap(),
        "--quantize",
        "nf4",
        "--lora",
        "r=4,alpha=8,dropout=0.0",
        "--targets",
        "q_proj,v_proj",
        "--epochs",
        "1",
        "--lr",
        "0.02",
        "--batch-size",
        "2",
        "--grad-accum",
        "2",
        "--max-seq-len",
        "32",
        "--seed",
        "0",
        "--out",
        qlora_out.to_str().unwrap(),
    ]);
    assert!(ok, "qlora finetune failed: {err}\n{out}");
    assert!(qlora_out.join("checkpoint/checkpoint.json").exists());
    let (ok, out, err) = run(&[
        "eval",
        "--base",
        base_bf16.to_str().unwrap(),
        "--quantize",
        "nf4",
        "--adapter",
        qlora_out.to_str().unwrap(),
        "--data",
        eval.to_str().unwrap(),
        "--batch-size",
        "2",
        "--warmup",
        "1",
        "--runs",
        "2",
        "--out",
        results.join("qlora-nf4.json").to_str().unwrap(),
    ]);
    assert!(ok, "qlora eval failed: {err}\n{out}");

    // Arm 4: PyTorch+PEFT reference formula on the same tiny eval split (no Python/PyTorch used).
    let reference = serde_json::json!({
        "arm": "pytorch-peft-reference-formula",
        "command": "flops_per_token = 6 * active_params (training), 2 * active_params (generation)",
        "perplexity": base_report["perplexity"],
        "exact_match": base_report["exact_match"],
        "latency": base_report["latency"],
        "model_sha256": sha256(&base_f32.join("config.json")),
        "data_sha256": sha256(&eval),
    });
    std::fs::write(
        results.join("pytorch-peft-reference-formula.json"),
        serde_json::to_string_pretty(&reference).unwrap(),
    )
    .unwrap();

    // manifest.json with SHA-256 checksums and schema validation of every results JSON.
    let manifest = serde_json::json!({
        "format": "telvax-llm-3b-benchmark-dryrun",
        "status": "cpu-tiny-fixture-only-no-3b-results",
        "model_config_sha256": sha256(&base_f32.join("config.json")),
        "train_sha256": sha256(&train),
        "eval_sha256": sha256(&eval),
        "arms": ["base", "lora-bf16", "qlora-nf4", "pytorch-peft-reference-formula"]
    });
    std::fs::write(results.join("manifest.json"), manifest.to_string()).unwrap();
    let out = Command::new("python3")
        .arg(&validator)
        .arg(&results)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "schema validation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[allow(clippy::bool_assert_comparison)]
fn finetune_resume_restores_optimizer_and_continues_steps() {
    let dir = temp_dir("resume");
    let base = dir.join("base");
    std::fs::create_dir_all(&base).unwrap();
    write_fixture(&base, true);
    let train = dir.join("train.jsonl");
    std::fs::write(&train, TRAIN_JSONL).unwrap();
    let base_s = base.to_str().unwrap();
    let train_s = train.to_str().unwrap();
    let common = [
        "finetune",
        "--base",
        base_s,
        "--data",
        train_s,
        "--lora",
        "r=4,alpha=8,dropout=0.0",
        "--targets",
        "q_proj,v_proj",
        "--lr",
        "0.02",
        "--batch-size",
        "2",
        "--grad-accum",
        "2",
        "--max-seq-len",
        "32",
        "--seed",
        "0",
    ];
    let first = dir.join("first");
    let mut a = common.to_vec();
    a.extend_from_slice(&["--epochs", "1", "--out", first.to_str().unwrap()]);
    let (ok, out, err) = run(&a);
    assert!(ok, "first finetune failed: {err}\n{out}");
    let first_report = json(&first.join("train_report.json"));
    assert_eq!(first_report["steps"].as_i64().unwrap(), 2);

    let second = dir.join("second");
    let ckpt = first.join("checkpoint");
    let ckpt_s = ckpt.to_str().unwrap();
    let out2_s = second.to_str().unwrap();
    let mut b = common.to_vec();
    b.extend_from_slice(&["--epochs", "2", "--resume", ckpt_s, "--out", out2_s]);
    let (ok, out, err) = run(&b);
    assert!(ok, "resumed finetune failed: {err}\n{out}");
    let report = json(&second.join("train_report.json"));
    assert_eq!(report["resumed"].as_bool().unwrap(), true);
    assert_eq!(report["steps"].as_i64().unwrap(), 4);
    assert!(report["final_loss"].as_f64().unwrap().is_finite());
    assert!(second.join("adapter_model.safetensors").exists());
}
