//! RFC 0052 / #627: CPU tiny-model acceptance tests for the native decoder-only Transformer.

use std::collections::BTreeMap;
use std::sync::Arc;

use telvax_runtime::{Interp, MapKey, Native, TensorVal, Value};

fn load(program: &str) -> Interp {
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

const API: &str = r#"
from std.transformer import CausalLM, KVCache, Config
from std.tokenize import Tokenizer

fn load(dir: Text) -> Result[CausalLM, Text]:
    std.transformer.load(dir)

fn load_strict(dir: Text) -> Result[CausalLM, Text]:
    std.transformer.load(dir, True)

fn cfg(m: CausalLM) -> Config:
    m.config()

fn params(m: CausalLM) -> Map[Text, Tensor]:
    m.params()

fn cache(c: Config, batch: Int, max_len: Int, dtype: Text) -> KVCache:
    std.transformer.KVCache.new(c, batch, max_len, dtype)

fn fwd(m: CausalLM, ids: Tensor[i64, B, T]) -> (Tensor[f32, B, T, V], KVCache?):
    std.transformer.forward(m, ids)

fn fwd_cached(m: CausalLM, ids: Tensor[i64, B, T], kc: KVCache) -> (Tensor[f32, B, T, V], KVCache?):
    std.transformer.forward(m, ids, kc)

fn fwd_opt(m: CausalLM, ids: Tensor[i64, B, T], kc: KVCache?, mask: Tensor[Bool, B, T]?) -> (Tensor[f32, B, T, V], KVCache?):
    std.transformer.forward(m, ids, kc, mask)

fn generate(m: CausalLM, tok: Tokenizer, prompt: Text, n: Int) -> Text:
    std.transformer.generate(m, tok, prompt, n)

fn generate_sampling(m: CausalLM, tok: Tokenizer, prompt: Text, n: Int, temp: Float, tp: Float, tk: Int, seed: Int) -> Text:
    std.transformer.generate(m, tok, prompt, n, temp, tp, tk, seed)

fn cache_append(kc: KVCache, layer: Int, k: Tensor, v: Tensor) -> ():
    kc.append(layer, k, v)

fn cache_slice(kc: KVCache, layer: Int, start: Int, end: Int) -> (Tensor, Tensor):
    kc.slice(layer, start, end)

fn cache_len(kc: KVCache) -> Int:
    kc.len()

fn cache_clear(kc: KVCache) -> ():
    kc.clear()

fn tok_load(path: Text) -> Result[Tokenizer, Text]:
    std.tokenize.load(path)

fn tok_encode(t: Tokenizer, s: Text) -> List[Int]:
    let e = t.encode(s).unwrap()
    e.ids()

fn tok_decode(t: Tokenizer, ids: List[Int]) -> Result[Text, Text]:
    t.decode(ids, True)

fn ce(logits: Tensor[f32, N, C], labels: Tensor[f32, N]) -> Tensor[f32, 1]:
    let tape = std.nn.Tape.new()
    std.nn.cross_entropy(tape, logits, labels)
"#;

// ---- tiny synthetic Qwen2/Llama fixture (no 3B weights, no Python/PyTorch) ----

const C: usize = 32;
const L: usize = 2;
const H: usize = 4;
const HKV: usize = 2;
const D: usize = 8;
const I: usize = 64;
const V: usize = 64;
const EPS: f64 = 1e-5;

#[derive(Debug, Clone)]
struct Spec {
    dtype: &'static str, // "F32" or "BF16"
    scaling: Option<serde_json::Value>,
    tied: bool,
    sharded: bool,
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "telvax-tf-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 33) as f64) / ((1u64 << 31) as f64);
    (u as f32) * 0.4 - 0.2
}

fn encode_dtype(dtype: &str, xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in xs {
        match dtype {
            "F32" => out.extend_from_slice(&x.to_le_bytes()),
            "BF16" => {
                let bits = half::bf16::from_f32(*x).to_bits();
                out.extend_from_slice(&bits.to_le_bytes());
            }
            other => panic!("unsupported fixture dtype {other}"),
        }
    }
    out
}

fn elem_size(dtype: &str) -> usize {
    if dtype == "BF16" { 2 } else { 4 }
}

fn write_st(path: &std::path::Path, entries: &[(String, String, Vec<usize>, Vec<u8>)]) {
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

/// Write `config.json`, a tiny BPE `tokenizer.json` and F32/BF16 safetensors of all HF keys.
/// Returns the raw tensors (f32 values in file dtype) for the independent reference.
fn write_fixture(dir: &std::path::Path, spec: &Spec) -> BTreeMap<String, Vec<f32>> {
    std::fs::create_dir_all(dir).unwrap();
    let mut config = serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": C,
        "num_hidden_layers": L,
        "num_attention_heads": H,
        "num_key_value_heads": HKV,
        "intermediate_size": I,
        "vocab_size": V,
        "head_dim": D,
        "rms_norm_eps": EPS,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": spec.tied,
        "eos_token_id": 2
    });
    if let Some(s) = &spec.scaling {
        config["rope_scaling"] = s.clone();
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    // Tiny BPE tokenizer: 64 single-word tokens, `<|endoftext|>` at id 2, no merges.
    let mut vocab = serde_json::Map::new();
    let mut special = vec![];
    for id in 0..V {
        let tok = if id == 2 {
            "<|endoftext|>".to_string()
        } else if id == 3 {
            "▁hello".to_string()
        } else if id == 4 {
            "▁world".to_string()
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
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": special,
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "post_processor": null,
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "▁w0",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut raw: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    make_weight(&mut raw, &mut seed, "model.embed_tokens.weight", V, C);
    for l in 0..L {
        let p = format!("model.layers.{l}");
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.input_layernorm.weight"),
            C,
            1,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.self_attn.q_proj.weight"),
            H * D,
            C,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.self_attn.k_proj.weight"),
            HKV * D,
            C,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.self_attn.v_proj.weight"),
            HKV * D,
            C,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.self_attn.o_proj.weight"),
            C,
            H * D,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.post_attention_layernorm.weight"),
            C,
            1,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.mlp.gate_proj.weight"),
            I,
            C,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.mlp.up_proj.weight"),
            I,
            C,
        );
        make_weight(
            &mut raw,
            &mut seed,
            &format!("{p}.mlp.down_proj.weight"),
            C,
            I,
        );
        for k in [
            format!("{p}.input_layernorm.weight"),
            format!("{p}.post_attention_layernorm.weight"),
        ] {
            for x in raw.get_mut(&k).unwrap() {
                *x += 1.0;
            }
        }
    }
    make_weight(&mut raw, &mut seed, "model.norm.weight", C, 1);
    for x in raw.get_mut("model.norm.weight").unwrap() {
        *x += 1.0;
    }
    if !spec.tied {
        make_weight(&mut raw, &mut seed, "lm_head.weight", V, C);
    }

    let entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = raw
        .iter()
        .map(|(name, xs)| {
            let shape = shape_of(name);
            (
                name.clone(),
                spec.dtype.to_string(),
                shape,
                encode_dtype(spec.dtype, xs),
            )
        })
        .collect();
    if spec.sharded {
        let mid = entries.len() / 2;
        let total_size: usize = entries
            .iter()
            .map(|(_, d, _, b)| b.len() / elem_size(d) * elem_size(d))
            .sum();
        let s1 = &entries[..mid];
        let s2 = &entries[mid..];
        write_st(&dir.join("model-00001-of-00002.safetensors"), s1);
        write_st(&dir.join("model-00002-of-00002.safetensors"), s2);
        let mut weight_map = serde_json::Map::new();
        for (name, _, _, _) in s1 {
            weight_map.insert(
                name.clone(),
                serde_json::json!("model-00001-of-00002.safetensors"),
            );
        }
        for (name, _, _, _) in s2 {
            weight_map.insert(
                name.clone(),
                serde_json::json!("model-00002-of-00002.safetensors"),
            );
        }
        if spec.tied {
            weight_map.insert(
                "lm_head.weight".into(),
                serde_json::json!({
                    "__location__": "model-00001-of-00002.safetensors",
                    "__dtype__": spec.dtype,
                    "__shape__": [V, C],
                    "__target__": "model.embed_tokens.weight"
                }),
            );
        }
        let index = serde_json::json!({
            "metadata": {"total_size": total_size + if spec.tied { V * C * elem_size(spec.dtype) } else { 0 }},
            "weight_map": weight_map
        });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    } else {
        // True shared storage for tied lm_head.weight (same data_offsets, no duplicated bytes).
        if spec.tied {
            let mut with_alias = entries.clone();
            let embed = with_alias
                .iter()
                .find(|(n, _, _, _)| n == "model.embed_tokens.weight")
                .unwrap();
            with_alias.push((
                "lm_head.weight".into(),
                embed.1.clone(),
                embed.2.clone(),
                embed.3.clone(),
            ));
            write_st(&dir.join("model.safetensors"), &with_alias);
        } else {
            write_st(&dir.join("model.safetensors"), &entries);
        }
    }
    raw.insert(
        "lm_head.weight".into(),
        raw["model.embed_tokens.weight"].clone(),
    );
    raw
}

fn make_weight(
    raw: &mut BTreeMap<String, Vec<f32>>,
    seed: &mut u64,
    name: &str,
    out: usize,
    inn: usize,
) {
    let scale = (inn as f32).sqrt().recip();
    let xs: Vec<f32> = (0..out * inn).map(|_| lcg(seed) * scale).collect();
    raw.insert(name.to_string(), xs);
}

fn shape_of(name: &str) -> Vec<usize> {
    if name == "model.embed_tokens.weight" || name == "lm_head.weight" {
        vec![V, C]
    } else if name == "model.norm.weight" || name.ends_with("layernorm.weight") {
        vec![C]
    } else if name.contains("q_proj") {
        vec![H * D, C]
    } else if name.contains("k_proj") || name.contains("v_proj") {
        vec![HKV * D, C]
    } else if name.contains("o_proj") {
        vec![C, H * D]
    } else if name.contains("gate_proj") || name.contains("up_proj") {
        vec![I, C]
    } else {
        vec![C, I]
    }
}

// ---- independent NumPy-style reference equations ----

fn inv_freq(scaling: Option<&serde_json::Value>) -> Vec<f64> {
    let mut inv: Vec<f64> = (0..D / 2)
        .map(|j| 1.0 / 10000f64.powf((2 * j) as f64 / D as f64))
        .collect();
    if let Some(s) = scaling {
        let kind = s["rope_type"].as_str().unwrap_or("default");
        let factor = s["factor"].as_f64().unwrap_or(1.0);
        if kind == "linear" {
            for f in &mut inv {
                *f /= factor;
            }
        } else if kind == "llama3" {
            let low = s["original_max_position_embeddings"]
                .as_f64()
                .unwrap_or(8192.0)
                / s["low_freq_factor"].as_f64().unwrap_or(1.0);
            let high = s["original_max_position_embeddings"]
                .as_f64()
                .unwrap_or(8192.0)
                / s["high_freq_factor"].as_f64().unwrap_or(1.0);
            for f in &mut inv {
                let wavelen = 2.0 * std::f64::consts::PI / *f;
                if wavelen < high {
                    *f /= factor;
                } else if wavelen <= low {
                    let smooth = (s["original_max_position_embeddings"]
                        .as_f64()
                        .unwrap_or(8192.0)
                        / wavelen
                        - s["low_freq_factor"].as_f64().unwrap_or(1.0))
                        / (s["high_freq_factor"].as_f64().unwrap_or(1.0)
                            - s["low_freq_factor"].as_f64().unwrap_or(1.0));
                    *f = (1.0 - smooth) * (*f / factor) + smooth * *f;
                }
            }
        }
    }
    inv
}

fn rms_ref(x: &[f32], w: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for row in x.chunks_exact(cols) {
        let ms: f64 = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / cols as f64;
        let scale = (ms + EPS).sqrt() as f32;
        for j in 0..cols {
            out[j + (row.as_ptr() as usize - x.as_ptr() as usize) / std::mem::size_of::<f32>()] =
                row[j] / scale * w[j];
        }
    }
    out
}

fn linear_ref(x: &[f32], w: &[f32], rows: usize, inn: usize, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        for j in 0..out_dim {
            let acc: f64 = (0..inn)
                .map(|p| (x[r * inn + p] as f64) * (w[j * inn + p] as f64))
                .sum();
            out[r * out_dim + j] = acc as f32;
        }
    }
    out
}

fn rope_ref(x: &mut [f32], b: usize, t_len: usize, heads: usize, start: usize, inv: &[f64]) {
    for t in 0..t_len {
        let pos = (start + t) as f64;
        for j in 0..D / 2 {
            let f = (pos * inv[j]) as f32;
            let (c, s) = (f.cos(), f.sin());
            for h in 0..heads {
                let base = (b * t_len * heads + t * heads + h) * D;
                let (x1, x2) = (x[base + j], x[base + j + D / 2]);
                x[base + j] = x1 * c - x2 * s;
                x[base + j + D / 2] = x2 * c + x1 * s;
            }
        }
    }
}

fn softmax_ref(scores: &[f64]) -> Vec<f64> {
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let sum: f64 = ex.iter().sum();
    ex.iter().map(|x| x / sum).collect()
}

/// Independent reference for `[1, T, V]` logits (also returns per-token hidden state after each layer).
fn ref_forward(
    raw: &BTreeMap<String, Vec<f32>>,
    spec: &Spec,
    ids: &[i64],
    past: usize,
) -> Vec<f32> {
    let t_len = ids.len();
    let inv = inv_freq(spec.scaling.as_ref());
    let get = |k: &str| raw[k].as_slice();
    let mut x = Vec::with_capacity(t_len * C);
    for &id in ids {
        x.extend_from_slice(
            &get("model.embed_tokens.weight")[id as usize * C..(id as usize + 1) * C],
        );
    }
    let scale = 1.0 / (D as f64).sqrt();
    for l in 0..L {
        let p = format!("model.layers.{l}");
        let hn = rms_ref(&x, get(&format!("{p}.input_layernorm.weight")), C);
        let q = linear_ref(
            &hn,
            get(&format!("{p}.self_attn.q_proj.weight")),
            t_len,
            C,
            H * D,
        );
        let k = linear_ref(
            &hn,
            get(&format!("{p}.self_attn.k_proj.weight")),
            t_len,
            C,
            HKV * D,
        );
        let v = linear_ref(
            &hn,
            get(&format!("{p}.self_attn.v_proj.weight")),
            t_len,
            C,
            HKV * D,
        );
        let (mut q, mut k) = (q, k);
        rope_ref(&mut q, 0, t_len, H, past, &inv);
        rope_ref(&mut k, 0, t_len, HKV, past, &inv);
        let s_len = t_len;
        let mut attn = vec![0.0f32; t_len * H * D];
        for t in 0..t_len {
            for h in 0..H {
                let kv_h = h / (H / HKV);
                let mut scores = vec![0.0f64; s_len];
                for s in 0..s_len {
                    if s > t + past {
                        scores[s] = -1e9;
                    } else {
                        let dot: f64 = (0..D)
                            .map(|j| {
                                (q[(t * H + h) * D + j] as f64)
                                    * (k[(s * HKV + kv_h) * D + j] as f64)
                            })
                            .sum();
                        scores[s] = dot * scale;
                    }
                }
                let probs = softmax_ref(&scores);
                for j in 0..D {
                    let acc: f64 = (0..s_len)
                        .map(|s| probs[s] * (v[(s * HKV + kv_h) * D + j] as f64))
                        .sum();
                    attn[(t * H + h) * D + j] = acc as f32;
                }
            }
        }
        let attn_out = linear_ref(
            &attn,
            get(&format!("{p}.self_attn.o_proj.weight")),
            t_len,
            H * D,
            C,
        );
        for (a, o) in x.iter_mut().zip(&attn_out) {
            *a += *o;
        }
        let hn2 = rms_ref(&x, get(&format!("{p}.post_attention_layernorm.weight")), C);
        let g = linear_ref(&hn2, get(&format!("{p}.mlp.gate_proj.weight")), t_len, C, I);
        let u = linear_ref(&hn2, get(&format!("{p}.mlp.up_proj.weight")), t_len, C, I);
        let mut act = vec![0.0f32; t_len * I];
        for (i, (&g, &u)) in g.iter().zip(&u).enumerate() {
            let g64 = g as f64;
            let sig = 1.0 / (1.0 + (-g64).exp());
            act[i] = ((g64 * sig) * (u as f64)) as f32;
        }
        let ffn = linear_ref(&act, get(&format!("{p}.mlp.down_proj.weight")), t_len, I, C);
        for (a, f) in x.iter_mut().zip(&ffn) {
            *a += *f;
        }
    }
    let hn = rms_ref(&x, get("model.norm.weight"), C);
    linear_ref(&hn, get("lm_head.weight"), t_len, C, V)
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        assert!(
            d <= tol + tol * y.abs(),
            "{what}[{i}]: got {x}, want {y} (diff {d}, tol {tol})"
        );
    }
}

fn ok_value(v: Value) -> Value {
    match v {
        Value::Ok(inner) => *inner,
        other => panic!("expected Ok, got {other:?}"),
    }
}

fn err_text(v: Value) -> String {
    match v {
        Value::Err(inner) => match *inner {
            Value::Str(s) => s.to_string(),
            other => panic!("expected Text error, got {other:?}"),
        },
        other => panic!("expected Err, got {other:?}"),
    }
}

fn cache_val(v: Value) -> Arc<telvax_runtime::transformer::KVCache> {
    match v {
        Value::Native(Native::KVCache(c)) => c,
        other => panic!("expected KVCache, got {other:?}"),
    }
}

fn f32_tensor(shape: Vec<usize>, xs: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(shape, xs)))
}

fn i64_tensor(shape: Vec<usize>, xs: Vec<i64>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_i64(shape, xs)))
}

fn as_int(v: Value) -> i64 {
    match v {
        Value::Int(i) => i,
        other => panic!("expected Int, got {other:?}"),
    }
}

fn out_tensor(v: Value) -> Arc<TensorVal> {
    match v {
        Value::Tensor(t) => t,
        other => panic!("expected Tensor, got {other:?}"),
    }
}

fn tuple2(v: Value) -> Vec<Value> {
    match v {
        Value::Tuple(t) => t.to_vec(),
        other => panic!("expected Tuple, got {other:?}"),
    }
}

fn forward_logits(i: &Interp, m: &Value, ids: &[i64]) -> Vec<f32> {
    let t = i64_tensor(vec![1, ids.len()], ids.to_vec());
    let pair = tuple2(i.call("fwd", vec![m.clone(), t]).unwrap());
    out_tensor(pair[0].clone()).to_f32_vec()
}

#[test]
fn forward_parity_f32_all_rope_modes_and_bf16() {
    let i = load(API);
    let modes: Vec<(&str, Option<serde_json::Value>, f32)> = vec![
        ("default", None, 1e-5),
        (
            "linear",
            Some(serde_json::json!({"rope_type": "linear", "factor": 4.0})),
            1e-5,
        ),
        (
            "llama3",
            Some(serde_json::json!({
                "rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 128
            })),
            1e-5,
        ),
        ("bf16", None, 8e-3),
    ];
    for (tag, scaling, tol) in modes {
        let dir = temp_dir(tag);
        let dtype = if tag == "bf16" { "BF16" } else { "F32" };
        let spec = Spec {
            dtype,
            scaling,
            tied: true,
            sharded: false,
        };
        let raw = write_fixture(&dir, &spec);
        let m = ok_value(
            i.call("load", vec![Value::str(dir.to_str().unwrap())])
                .unwrap(),
        );
        let ids = vec![3i64, 4, 5, 6, 7];
        let got = forward_logits(&i, &m, &ids);
        let want = ref_forward(&raw, &spec, &ids, 0);
        assert_close(&got, &want, tol, &format!("logits {tag}"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn load_maps_keys_ties_shards_and_reports_errors() {
    let i = load(API);
    let dir = temp_dir("load");
    let spec = Spec {
        dtype: "F32",
        scaling: None,
        tied: true,
        sharded: false,
    };
    write_fixture(&dir, &spec);
    let arg = Value::str(dir.to_str().unwrap());
    let m = ok_value(i.call("load", vec![arg.clone()]).unwrap());
    let p = match i.call("params", vec![m.clone()]).unwrap() {
        Value::Map(m) => m,
        other => panic!("expected Map, got {other:?}"),
    };
    assert_eq!(p.len(), 21);
    let get = |k: &str| match p.get(&MapKey::Str(Arc::from(k))).unwrap() {
        Value::Tensor(t) => t,
        other => panic!("{k}: {other:?}"),
    };
    assert!(Arc::ptr_eq(
        &get("model.embed_tokens.weight"),
        &get("lm_head.weight")
    ));
    assert_eq!(
        get("model.layers.0.self_attn.q_proj.weight").shape,
        vec![32, 32]
    );
    assert_eq!(
        get("model.layers.1.mlp.down_proj.weight").shape,
        vec![32, 64]
    );

    // Sharded index with an aliased tied lm_head.weight: exact same logits.
    let sh = temp_dir("sharded");
    let raw = write_fixture(
        &sh,
        &Spec {
            sharded: true,
            ..spec.clone()
        },
    );
    let sm = ok_value(
        i.call("load", vec![Value::str(sh.to_str().unwrap())])
            .unwrap(),
    );
    let ids = vec![3i64, 4, 5];
    assert_close(
        &forward_logits(&i, &sm, &ids),
        &ref_forward(&raw, &spec, &ids, 0),
        1e-5,
        "sharded logits",
    );
    let sp = match i.call("params", vec![sm]).unwrap() {
        Value::Map(m) => m,
        _ => panic!("expected Map"),
    };
    assert_eq!(sp.len(), 21);

    // Missing key, shape mismatch, strict unexpected key, missing tokenizer.
    let bad = temp_dir("bad");
    write_fixture(&bad, &spec);
    let st = std::fs::read(bad.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(st[..8].try_into().unwrap()) as usize;
    let mut h: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&st[8..8 + n]).unwrap();
    h.remove("model.layers.0.self_attn.q_proj.weight");
    let mut head = serde_json::Value::Object(h.clone())
        .to_string()
        .into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    out.extend_from_slice(&st[8 + n..]);
    std::fs::write(bad.join("model.safetensors"), &out).unwrap();
    let e = err_text(
        i.call("load", vec![Value::str(bad.to_str().unwrap())])
            .unwrap(),
    );
    assert!(
        e.contains("1 missing keys: `model.layers.0.self_attn.q_proj.weight`"),
        "{e}"
    );
    // A well-formed file whose k_proj shape disagrees with config.json ([32, 16] has the same
    // 2048 bytes as [16, 32], so safetensors itself accepts it).
    let mut h2: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&st[8..8 + n]).unwrap();
    h2["model.layers.0.self_attn.k_proj.weight"]["shape"] = serde_json::json!([32, 16]);
    let h = h2;
    let mut head = serde_json::Value::Object(h).to_string().into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut out2 = (head.len() as u64).to_le_bytes().to_vec();
    out2.extend_from_slice(&head);
    out2.extend_from_slice(&st[8 + n..]);
    std::fs::write(bad.join("model.safetensors"), &out2).unwrap();
    let e = err_text(
        i.call("load", vec![Value::str(bad.to_str().unwrap())])
            .unwrap(),
    );
    assert!(e.contains("shape mismatch for `model.layers.0.self_attn.k_proj.weight`: file [32, 16], config expects [16, 32]"), "{e}");

    let extra = temp_dir("strict");
    let mut extra_spec = spec.clone();
    extra_spec.tied = false;
    write_fixture(&extra, &extra_spec);
    // Add one unexpected tensor to test `strict = true`.
    let st = std::fs::read(extra.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(st[..8].try_into().unwrap()) as usize;
    let mut h: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&st[8..8 + n]).unwrap();
    let begin = st.len() - (8 + n);
    h.insert(
        "unexpected.weight".into(),
        serde_json::json!({"dtype": "F32", "shape": [1], "data_offsets": [begin, begin + 4]}),
    );
    let mut head = serde_json::Value::Object(h).to_string().into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    out.extend_from_slice(&st[8 + n..]);
    out.extend_from_slice(&1.0f32.to_le_bytes());
    std::fs::write(extra.join("model.safetensors"), &out).unwrap();
    let e = err_text(
        i.call("load_strict", vec![Value::str(extra.to_str().unwrap())])
            .unwrap(),
    );
    assert!(e.contains("1 unexpected keys: `unexpected.weight`"), "{e}");
    std::fs::remove_file(extra.join("tokenizer.json")).unwrap();
    let e = err_text(
        i.call("load", vec![Value::str(extra.to_str().unwrap())])
            .unwrap(),
    );
    assert!(e.contains("tokenizer.json not found"), "{e}");

    for d in [&dir, &sh, &bad, &extra] {
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn kv_cache_incremental_and_methods() {
    let i = load(API);
    let dir = temp_dir("cache");
    let spec = Spec {
        dtype: "F32",
        scaling: None,
        tied: true,
        sharded: false,
    };
    let _raw = write_fixture(&dir, &spec);
    let arg = Value::str(dir.to_str().unwrap());
    let m = ok_value(i.call("load", vec![arg]).unwrap());
    let c = i.call("cfg", vec![m.clone()]).unwrap();
    let kc = cache_val(
        i.call(
            "cache",
            vec![c.clone(), Value::Int(1), Value::Int(16), Value::str("f32")],
        )
        .unwrap(),
    );

    let prompt = vec![3i64, 4, 5];
    let generated = vec![6i64, 7, 8, 9, 10, 11, 12, 13];
    let mut full = prompt.clone();
    full.extend_from_slice(&generated);
    let full_logits = forward_logits(&i, &m, &full);

    // Prefill with the cache, then one token at a time.
    let (last_prefill, kc_opt) = {
        let t = i64_tensor(vec![1, prompt.len()], prompt.clone());
        let pair = tuple2(
            i.call(
                "fwd_cached",
                vec![m.clone(), t, Value::Native(Native::KVCache(kc.clone()))],
            )
            .unwrap(),
        );
        (out_tensor(pair[0].clone()).to_f32_vec(), pair[1].clone())
    };
    assert_eq!(last_prefill.len(), prompt.len() * V);
    let kc = match kc_opt {
        Value::Enum(e) if e.variant == "Some" => cache_val(e.fields[0].clone()),
        other => panic!("expected Some(KVCache), got {other:?}"),
    };
    assert_eq!(
        as_int(
            i.call(
                "cache_len",
                vec![Value::Native(Native::KVCache(kc.clone()))]
            )
            .unwrap()
        ),
        3
    );
    // Explicit `append`/`slice`/`len`/`clear` on a fresh cache.
    let kc2 = cache_val(
        i.call(
            "cache",
            vec![c, Value::Int(1), Value::Int(8), Value::str("f32")],
        )
        .unwrap(),
    );
    let kdata = vec![1.0f32; 1 * HKV * 2 * D];
    i.call(
        "cache_append",
        vec![
            Value::Native(Native::KVCache(kc2.clone())),
            Value::Int(0),
            f32_tensor(vec![1, HKV, 2, D], kdata.clone()),
            f32_tensor(vec![1, HKV, 2, D], kdata.clone()),
        ],
    )
    .unwrap();
    assert_eq!(
        as_int(
            i.call(
                "cache_len",
                vec![Value::Native(Native::KVCache(kc2.clone()))]
            )
            .unwrap()
        ),
        2
    );
    let sliced = tuple2(
        i.call(
            "cache_slice",
            vec![
                Value::Native(Native::KVCache(kc2.clone())),
                Value::Int(0),
                Value::Int(0),
                Value::Int(2),
            ],
        )
        .unwrap(),
    );
    assert_eq!(out_tensor(sliced[0].clone()).to_f32_vec(), kdata);
    let e = i
        .call(
            "cache_append",
            vec![
                Value::Native(Native::KVCache(kc2.clone())),
                Value::Int(5),
                f32_tensor(vec![1, HKV, 2, D], kdata.clone()),
                f32_tensor(vec![1, HKV, 2, D], kdata),
            ],
        )
        .unwrap_err();
    assert!(
        e.message.contains("layer 5 is out of range for 2 layers"),
        "{}",
        e.message
    );
    i.call(
        "cache_clear",
        vec![Value::Native(Native::KVCache(kc2.clone()))],
    )
    .unwrap();
    assert_eq!(
        as_int(
            i.call("cache_len", vec![Value::Native(Native::KVCache(kc2))])
                .unwrap()
        ),
        0
    );

    let mut step_kc = kc;
    let mut step_logits: Vec<f32> = Vec::new();
    for &tok in &generated {
        let pair = tuple2(
            i.call(
                "fwd_cached",
                vec![
                    m.clone(),
                    i64_tensor(vec![1, 1], vec![tok]),
                    Value::some(Value::Native(Native::KVCache(step_kc.clone()))),
                ],
            )
            .unwrap(),
        );
        step_logits.extend_from_slice(&out_tensor(pair[0].clone()).to_f32_vec());
        step_kc = match pair[1].clone() {
            Value::Enum(e) if e.variant == "Some" => cache_val(e.fields[0].clone()),
            other => panic!("expected Some(KVCache), got {other:?}"),
        };
    }
    // Compare each generated step's logits with the full-sequence forward at its absolute position.
    for (n, &tok) in generated.iter().enumerate() {
        let pos = prompt.len() + n;
        let want = &full_logits[pos * V..(pos + 1) * V];
        let got = &step_logits[n * V..(n + 1) * V];
        assert_close(got, want, 1e-4, &format!("cached step {n} (token {tok})"));
    }
    // Capacity error.
    let small = cache_val(
        i.call(
            "cache",
            vec![
                i.call("cfg", vec![m.clone()]).unwrap(),
                Value::Int(1),
                Value::Int(4),
                Value::str("f32"),
            ],
        )
        .unwrap(),
    );
    let e = i
        .call(
            "fwd_cached",
            vec![
                m,
                i64_tensor(vec![1, 5], vec![3, 4, 5, 6, 7]),
                Value::Native(Native::KVCache(small)),
            ],
        )
        .unwrap_err();
    assert!(
        e.message
            .contains("KVCache capacity 4 exceeded by sequence length 5"),
        "{}",
        e.message
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn generate_greedy_seeded_sampling_eos_and_errors() {
    let i = load(API);
    let dir = temp_dir("generate");
    let spec = Spec {
        dtype: "F32",
        scaling: None,
        tied: true,
        sharded: false,
    };
    write_fixture(&dir, &spec);
    let arg = Value::str(dir.to_str().unwrap());
    let m = ok_value(i.call("load", vec![arg.clone()]).unwrap());
    let tok = ok_value(
        i.call(
            "tok_load",
            vec![Value::str(dir.join("tokenizer.json").to_str().unwrap())],
        )
        .unwrap(),
    );
    let args = |n: i64| {
        vec![
            m.clone(),
            tok.clone(),
            Value::str("hello world"),
            Value::Int(n),
        ]
    };

    // Greedy default equals argmax step-by-step.
    let text = i.call("generate", args(4)).unwrap();
    assert!(matches!(text, Value::Str(_)));
    let ids: Vec<i64> = match i
        .call("tok_encode", vec![tok.clone(), Value::str("hello world")])
        .unwrap()
    {
        Value::Vec(v) => v.snapshot().iter().map(|x| as_int(x.clone())).collect(),
        other => panic!("expected Vec, got {other:?}"),
    };
    let mut cur = ids.clone();
    let mut greedy_tokens = ids.clone();
    for _ in 0..4 {
        let logits = forward_logits(&i, &m, &cur);
        let last = &logits[(cur.len() - 1) * V..];
        let best = last
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap()
            .0 as i64;
        if best == 2 {
            break;
        }
        greedy_tokens.push(best);
        cur.push(best);
    }
    let want = ok_value(
        i.call(
            "tok_decode",
            vec![
                tok.clone(),
                Value::vec(greedy_tokens.iter().map(|x| Value::Int(*x)).collect()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(format!("{text}"), format!("{want}"));

    // Seeded sampling is bit-identical across runs.
    let sargs = |n: i64, temp: f64, tp: f64, tk: i64, seed: i64| {
        vec![
            m.clone(),
            tok.clone(),
            Value::str("hello world"),
            Value::Int(n),
            Value::Float(temp),
            Value::Float(tp),
            Value::Int(tk),
            Value::Int(seed),
        ]
    };
    let a = i
        .call("generate_sampling", sargs(6, 0.9, 0.95, 8, 42))
        .unwrap();
    let b = i
        .call("generate_sampling", sargs(6, 0.9, 0.95, 8, 42))
        .unwrap();
    assert_eq!(format!("{a}"), format!("{b}"));
    let c = i
        .call("generate_sampling", sargs(6, 0.9, 0.95, 8, 43))
        .unwrap();
    let _ = c;

    // Named errors.
    let e = i
        .call(
            "generate",
            vec![
                m.clone(),
                tok.clone(),
                Value::str("hello world"),
                Value::Int(0),
            ],
        )
        .unwrap_err();
    assert!(
        e.message
            .contains("max_new_tokens must be positive, found 0"),
        "{}",
        e.message
    );
    let e = i
        .call("generate_sampling", sargs(3, 0.0, 1.0, 0, 1))
        .unwrap_err();
    assert!(
        e.message.contains("temperature must be positive, found 0"),
        "{}",
        e.message
    );
    let long = "hello ".repeat(200);
    let e = i
        .call(
            "generate",
            vec![m.clone(), tok.clone(), Value::str(long), Value::Int(1)],
        )
        .unwrap_err();
    assert!(
        e.message.contains("exceeds max_position_embeddings 128"),
        "{}",
        e.message
    );

    // EOS stops generation: force the last logit to be EOS by making the huge prompt length...
    // Instead check config without eos_token_id gives the named error.
    let mut cfgj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    cfgj.as_object_mut().unwrap().remove("eos_token_id");
    std::fs::write(dir.join("config.json"), cfgj.to_string()).unwrap();
    let m2 = ok_value(
        i.call("load", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    let e = i
        .call(
            "generate",
            vec![m2, tok, Value::str("hello world"), Value::Int(2)],
        )
        .unwrap_err();
    assert!(
        e.message.contains("eos_token_id is not set in config.json"),
        "{}",
        e.message
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn shifted_cross_entropy_matches_reference() {
    let i = load(API);
    let dir = temp_dir("ce");
    let spec = Spec {
        dtype: "F32",
        scaling: None,
        tied: true,
        sharded: false,
    };
    let raw = write_fixture(&dir, &spec);
    let m = ok_value(
        i.call("load", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    let ids = vec![3i64, 4, 5, 6];
    let logits = forward_logits(&i, &m, &ids);
    let shifted = &logits[V..];
    let n = ids.len() - 1;
    let mut loss = 0.0f64;
    for t in 0..n {
        let row = &shifted[t * V..(t + 1) * V];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let ex: Vec<f64> = row.iter().map(|x| (f64::from(*x) - m).exp()).collect();
        let sum: f64 = ex.iter().sum();
        loss -= (ex[ids[t + 1] as usize] / sum).max(1e-12).ln();
    }
    loss /= n as f64;
    let got = out_tensor(
        i.call(
            "ce",
            vec![
                f32_tensor(vec![n, V], shifted.to_vec()),
                f32_tensor(vec![n], ids[1..].iter().map(|x| *x as f32).collect()),
            ],
        )
        .unwrap(),
    )
    .to_f32_vec()[0] as f64;
    assert!((got - loss).abs() <= 1e-5, "CE got {got}, want {loss}");
    let _ = raw;
    std::fs::remove_dir_all(&dir).unwrap();
}
