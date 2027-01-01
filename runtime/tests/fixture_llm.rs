//! Shared tiny synthetic Qwen2/Llama CPU fixture for RFC 0053 / RFC 0054 acceptance tests.
//! No GPU, no real 3B weights, no Python/PyTorch.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use telvax_runtime::{Interp, Value};

pub const C: usize = 32;
pub const L: usize = 2;
pub const H: usize = 4;
pub const HKV: usize = 2;
pub const D: usize = 8;
pub const I: usize = 64;
pub const V: usize = 64;
pub const EPS: f64 = 1e-5;

pub fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "telvax-llm-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 33) as f64) / ((1u64 << 31) as f64);
    (u as f32) * 0.4 - 0.2
}

pub fn encode_dtype(dtype: &str, xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in xs {
        match dtype {
            "F32" => out.extend_from_slice(&x.to_le_bytes()),
            "BF16" => out.extend_from_slice(&half::bf16::from_f32(*x).to_bits().to_le_bytes()),
            other => panic!("unsupported fixture dtype {other}"),
        }
    }
    out
}

pub fn write_st(path: &Path, entries: &[(String, String, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let begin = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
        );
    }
    let mut head = serde_json::Value::Object(header).to_string().into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// Writes `config.json`, a tiny BPE `tokenizer.json` and F32/BF16 safetensors of all HF keys.
/// Returns all raw f32 tensors for independent numerical references.
pub fn write_fixture(dir: &Path, dtype: &str, tied: bool) -> BTreeMap<String, Vec<f32>> {
    std::fs::create_dir_all(dir).unwrap();
    let config = serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": C, "num_hidden_layers": L, "num_attention_heads": H,
        "num_key_value_heads": HKV, "intermediate_size": I, "vocab_size": V,
        "head_dim": D, "rms_norm_eps": EPS, "rope_theta": 10000.0,
        "max_position_embeddings": 128, "tie_word_embeddings": tied, "eos_token_id": 2
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut vocab = serde_json::Map::new();
    let mut special = vec![];
    for id in 0..V {
        let tok = if id == 2 {
            "<|endoftext|>".to_string()
        } else if id == 3 {
            "▁hello".to_string()
        } else if id == 4 {
            "▁world".to_string()
        } else if id == 5 {
            "▁telvax".to_string()
        } else if id == 6 {
            "▁good".to_string()
        } else if id == 7 {
            "▁morning".to_string()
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
    let mut raw: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut make = |name: &str, rows: usize, cols: usize| {
        let v: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        raw.insert(name.to_string(), v);
    };
    make("model.embed_tokens.weight", V, C);
    for l in 0..L {
        let p = format!("model.layers.{l}");
        make(&format!("{p}.input_layernorm.weight"), C, 1);
        make(&format!("{p}.self_attn.q_proj.weight"), H * D, C);
        make(&format!("{p}.self_attn.k_proj.weight"), HKV * D, C);
        make(&format!("{p}.self_attn.v_proj.weight"), HKV * D, C);
        make(&format!("{p}.self_attn.o_proj.weight"), C, H * D);
        make(&format!("{p}.post_attention_layernorm.weight"), C, 1);
        make(&format!("{p}.mlp.gate_proj.weight"), I, C);
        make(&format!("{p}.mlp.up_proj.weight"), I, C);
        make(&format!("{p}.mlp.down_proj.weight"), C, I);
    }
    make("model.norm.weight", C, 1);
    if !tied {
        make("lm_head.weight", V, C);
    }
    let entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = raw
        .iter()
        .map(|(name, vals)| {
            let shape = if name == "model.embed_tokens.weight" || name == "lm_head.weight" {
                vec![V, C]
            } else if name.ends_with("layernorm.weight") || name == "model.norm.weight" {
                vec![C]
            } else if name.contains("q_proj") {
                vec![H * D, C]
            } else if name.contains("k_proj") || name.contains("v_proj") {
                vec![HKV * D, C]
            } else if name.contains("o_proj") {
                vec![C, H * D]
            } else if name.contains("down_proj") {
                vec![C, I]
            } else {
                vec![I, C]
            };
            (
                name.clone(),
                dtype.to_string(),
                shape,
                encode_dtype(dtype, vals),
            )
        })
        .collect();
    write_st(&dir.join("model.safetensors"), &entries);
    raw
}

/// 8-record synthetic SFT corpus (train) and 4-record held-out eval split.
pub const TRAIN_JSONL: &str = r#"{"prompt": "hello", "completion": "world"}
{"prompt": "hello world", "completion": "telvax"}
{"prompt": "telvax", "completion": "good morning"}
{"prompt": "good", "completion": "morning"}
{"prompt": "world hello", "completion": "telvax good"}
{"prompt": "morning", "completion": "hello world"}
{"prompt": "hello telvax", "completion": "good world"}
{"prompt": "good morning", "completion": "hello telvax"}
"#;

pub const EVAL_JSONL: &str = r#"{"prompt": "hello", "completion": "telvax"}
{"prompt": "telvax", "completion": "world"}
{"prompt": "world", "completion": "good morning"}
{"prompt": "good", "completion": "telvax hello"}
"#;

pub fn write_jsonl(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

/// Writes the same 8 SFT records to Parquet with `prompt` and `completion` string columns.
pub fn write_parquet(path: &Path) {
    use arrow::array::StringArray;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    let schema = std::sync::Arc::new(Schema::new(vec![
        Field::new("prompt", DataType::Utf8, false),
        Field::new("completion", DataType::Utf8, false),
    ]));
    let (mut prompts, mut completions) = (Vec::new(), Vec::new());
    for line in TRAIN_JSONL.lines() {
        let j: serde_json::Value = serde_json::from_str(line).unwrap();
        prompts.push(j["prompt"].as_str().unwrap().to_string());
        completions.push(j["completion"].as_str().unwrap().to_string());
    }
    let batch = RecordBatch::try_new(
        schema,
        vec![
            std::sync::Arc::new(StringArray::from(prompts)),
            std::sync::Arc::new(StringArray::from(completions)),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

pub fn run(program: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(program);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags
            .iter()
            .map(|d| format!(
                "{} @ {:?}: {:?}",
                &program[d.span.start..d.span.end],
                d.span,
                d.message
            ))
            .collect::<Vec<_>>()
    );
    Interp::new(hir).unwrap()
}

pub fn call(interp: &mut Interp, name: &str, args: Vec<Value>) -> Value {
    interp
        .call(name, args)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

pub fn ok(v: Value) -> Value {
    match v {
        Value::Ok(inner) => *inner,
        Value::Err(e) => panic!("unexpected Err: {e}"),
        other => panic!("expected Ok, got {}", other.type_name()),
    }
}

pub fn tensor_f32(v: &Value) -> Vec<f32> {
    match v {
        Value::Tensor(t) => t.to_f32_vec(),
        other => panic!("expected Tensor, got {}", other.type_name()),
    }
}

pub fn tensor_i64(v: &Value) -> Vec<i64> {
    match v {
        Value::Tensor(t) => t
            .array
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .values()
            .to_vec(),
        other => panic!("expected Tensor, got {}", other.type_name()),
    }
}
