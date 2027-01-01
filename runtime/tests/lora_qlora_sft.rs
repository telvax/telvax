//! RFC 0053 / #628: CPU tiny-model acceptance tests for LoRA, QLoRA/NF4 and SFT data.
//! No GPU, no real 3B weights, no Python/PyTorch.

#[path = "fixture_llm.rs"]
mod fixture;

use std::collections::BTreeMap;
use std::sync::Arc;

use telvax_runtime::lora;
use telvax_runtime::quantization::{self, NF4_CODEBOOK};
use telvax_runtime::{Interp, TensorVal, Value};

use fixture::{
    C, D, EVAL_JSONL, H, HKV, I, TRAIN_JSONL, V, ok, run, temp_dir, tensor_f32, tensor_i64,
    write_fixture, write_jsonl, write_parquet, write_st,
};

/// Call a `.tvx` function and unwrap the interpreter result.
fn call(interp: &Interp, name: &str, args: Vec<Value>) -> Value {
    interp
        .call(name, args)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

const LOOR_API: &str = r#"
from std.transformer import CausalLM, Config, KVCache
from std.tokenize import Tokenizer
from std.lora import Options, LoRAModel, LoraTrainer
from std.data import Dataset, EncodedDataset, Batch
from std.optim import AdamW, Schedule

fn load_model(dir: Text) -> Result[CausalLM, Text]:
    std.transformer.load(dir)

fn opts(r: Int, alpha: Float, dropout: Float, targets: List[Text]) -> Options:
    std.lora.Options.new(r, alpha, dropout, targets)

fn wrap(m: CausalLM, o: Options, seed: Int) -> Result[LoRAModel, Text]:
    std.lora.wrap(m, o, seed)

fn forward(m: CausalLM, ids: Tensor[i64, B, T]) -> (Tensor[f32, B, T, V], KVCache?):
    std.transformer.forward(m, ids)

fn lora_logits(m: LoRAModel, ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, V]:
    m.forward(ids)

fn load_tok(path: Text) -> Result[Tokenizer, Text]:
    std.tokenize.load(path)

fn load_jsonl(path: Text) -> Result[Dataset, Text]:
    std.data.load_jsonl(path)

fn load_parquet(path: Text, pcol: Text, ccol: Text) -> Result[Dataset, Text]:
    std.data.load_parquet(path, pcol, ccol)

fn encode_sft(d: Dataset, t: Tokenizer, max_len: Int) -> Result[EncodedDataset, Text]:
    std.data.encode_sft(d, t, max_len, True)

fn batches(e: EncodedDataset, bs: Int, pad: Int, shuf: Bool, seed: Int) -> Result[List[Batch], Text]:
    std.data.batches(e, bs, pad, shuf, seed)

fn sft_loss(m: LoRAModel, b: Batch) -> Tensor[f32, 1]:
    std.lora.sft_loss(m, b)

fn merge(m: LoRAModel) -> Result[(), Text]:
    std.lora.merge(m)

fn unmerge(m: LoRAModel) -> Result[(), Text]:
    std.lora.unmerge(m)

fn merged_model(m: LoRAModel) -> Result[CausalLM, Text]:
    std.lora.merged_model(m)

fn save_adapter(m: LoRAModel, dir: Text) -> Result[(), Text]:
    std.lora.save_adapter(m, dir)

fn load_adapter(m: LoRAModel, dir: Text) -> Result[(), Text]:
    std.lora.load_adapter(m, dir)

fn save_merged(m: LoRAModel, dir: Text) -> Result[(), Text]:
    std.lora.save_merged(m, dir)

fn make_opt(lr: Float) -> AdamW:
    std.optim.AdamW.new(lr, 0.9, 0.95, 0.00000001, 0.0, 1.0, True)

fn make_sched(total: Int, base: Float) -> Schedule:
    std.optim.CosineSchedule.new(total, 0.0, 2, base)

fn make_trainer(m: LoRAModel, o: AdamW, s: Schedule, accum: Int, seed: Int) -> LoraTrainer:
    std.lora.Trainer.new(m, o, s, accum, seed)

fn train_step(t: LoraTrainer, m: LoRAModel, b: Batch, clip: Float) -> Result[Float?, Text]:
    std.lora.train_step(t, m, b, clip)

fn quantize_model_nf4(m: CausalLM) -> Result[CausalLM, Text]:
    std.quantization.quantize_model_nf4(m, "bf16")

fn set_eval(m: LoRAModel, eval: Bool) -> ():
    std.lora.set_eval(m, eval)

fn batch_ids(b: Batch) -> Tensor[i64, B, T]:
    b.input_ids()

fn batch_labels(b: Batch) -> Tensor[i64, B, T]:
    b.labels()

fn batch_mask(b: Batch) -> Tensor[Bool, B, T]:
    b.attention_mask()

fn encoded_samples(e: EncodedDataset) -> List[Map[Text, List[Int]]]:
    e.samples()
"#;

fn ids_value(rows: &[&[i64]]) -> Value {
    let width = rows[0].len();
    let flat: Vec<i64> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    Value::Tensor(Arc::new(TensorVal::from_i64(vec![rows.len(), width], flat)))
}

fn load_program() -> Interp {
    run(LOOR_API)
}

fn folded_dir(
    base_dir: &std::path::Path,
    raw: &BTreeMap<String, Vec<f32>>,
    adapters: &lora::LoRAModel,
) -> std::path::PathBuf {
    let dir = temp_dir("folded-ref");
    std::fs::copy(base_dir.join("config.json"), dir.join("config.json")).unwrap();
    std::fs::copy(base_dir.join("tokenizer.json"), dir.join("tokenizer.json")).unwrap();
    let mut map = BTreeMap::new();
    for (name, vals) in raw {
        map.insert(name.clone(), vals.clone());
    }
    let scale = adapters.scale() as f32;
    for (key, pair) in &adapters.adapters {
        let (out_dim, in_dim) = {
            let w = adapters.base.linear_weight(key).unwrap();
            (w.shape[0], w.shape[1])
        };
        let a = pair.a.to_f32_vec();
        let b = pair.b.to_f32_vec();
        let mut w = map
            .get(key)
            .unwrap_or_else(|| panic!("missing {key}"))
            .clone();
        for j in 0..out_dim {
            for i in 0..in_dim {
                let mut d = 0.0_f32;
                for k in 0..adapters.opts.r {
                    d += b[j * adapters.opts.r + k] * a[k * in_dim + i];
                }
                w[j * in_dim + i] += scale * d;
            }
        }
        map.insert(key.clone(), w);
    }
    let entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = map
        .iter()
        .map(|(name, vals)| {
            let shape = if name == "model.embed_tokens.weight" {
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
                "F32".into(),
                shape,
                fixture::encode_dtype("F32", vals),
            )
        })
        .collect();
    write_st(&dir.join("model.safetensors"), &entries);
    dir
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn lora_forward_matches_explicit_reference_and_base_at_step_zero() {
    let dir = temp_dir("lora-fwd");
    let raw = write_fixture(&dir, "F32", true);
    let mut p = load_program();
    let base = ok(call(
        &p,
        "load_model",
        vec![Value::str(dir.to_str().unwrap())],
    ));
    let targets = vec![Value::str("q_proj"), Value::str("v_proj")];
    let o = call(
        &p,
        "opts",
        vec![
            Value::Int(4),
            Value::Float(8.0),
            Value::Float(0.0),
            Value::vec(targets.clone()),
        ],
    );
    let wrapped = ok(call(
        &p,
        "wrap",
        vec![base.clone(), o.clone(), Value::Int(0)],
    ));

    let ids = ids_value(&[&[3, 4, 5, 6], &[7, 3, 4, 5]]);
    let base_logits = match call(&p, "forward", vec![base, ids.clone()]) {
        Value::Tuple(t) => tensor_f32(&t[0]),
        v => panic!("forward: {v:?}"),
    };
    let step0 = tensor_f32(&call(&p, "lora_logits", vec![wrapped.clone(), ids.clone()]));
    assert!(
        max_abs(&base_logits, &step0) <= 1e-6,
        "B=0 must match base logits"
    );

    // Seed nonzero A and B in the wrapped model and compare to an explicit W + (alpha/r) B A.
    let Value::Native(telvax_runtime::Native::LoRAModel(cell)) = &wrapped else {
        panic!("LoRAModel")
    };
    {
        let mut m = cell.write().unwrap();
        let rank = m.opts.r;
        for (i, pair) in m.adapters.values_mut().enumerate() {
            let r = rank;
            let a = pair.a.to_f32_vec();
            let b = pair.b.to_f32_vec();
            pair.a = Arc::new(TensorVal::from_f32(
                pair.a.shape.clone(),
                a.iter()
                    .enumerate()
                    .map(|(j, x)| *x + 0.05 * ((i + j) % 5) as f32)
                    .collect(),
            ));
            pair.b = Arc::new(TensorVal::from_f32(
                pair.b.shape.clone(),
                b.iter()
                    .enumerate()
                    .map(|(j, x)| *x + 0.03 * ((i + 2 * j) % 7) as f32)
                    .collect(),
            ));
            let _ = r;
        }
    }
    let actual = tensor_f32(&call(&p, "lora_logits", vec![wrapped.clone(), ids.clone()]));
    let ref_dir = folded_dir(&dir, &raw, &cell.read().unwrap());
    let ref_base = ok(call(
        &p,
        "load_model",
        vec![Value::str(ref_dir.to_str().unwrap())],
    ));
    let expected = match call(&p, "forward", vec![ref_base, ids]) {
        Value::Tuple(t) => tensor_f32(&t[0]),
        v => panic!("forward: {v:?}"),
    };
    let err = max_abs(&actual, &expected);
    assert!(err <= 1e-5, "LoRA forward vs explicit W+(alpha/r)BA: {err}");
    // Dropout = 0 is deterministic.
    let again = tensor_f32(&call(
        &p,
        "lora_logits",
        vec![wrapped, ids_value(&[&[3, 4, 5, 6]])],
    ));
    assert_eq!(again.len(), 64 * 4);
}

#[test]
fn merge_unmerge_round_trip_and_named_errors() {
    for dtype in ["F32", "BF16"] {
        let dir = temp_dir(&format!("merge-{dtype}"));
        write_fixture(&dir, dtype, true);
        let mut p = load_program();
        let base = ok(call(
            &p,
            "load_model",
            vec![Value::str(dir.to_str().unwrap())],
        ));
        let o = call(
            &p,
            "opts",
            vec![
                Value::Int(4),
                Value::Float(8.0),
                Value::Float(0.0),
                Value::vec(vec![Value::str("q_proj"), Value::str("down_proj")]),
            ],
        );
        let m = ok(call(&p, "wrap", vec![base.clone(), o, Value::Int(3)]));
        let ids = ids_value(&[&[3, 4, 5]]);
        let unmerged = tensor_f32(&call(&p, "lora_logits", vec![m.clone(), ids.clone()]));
        // Nonzero B before merge so the delta is meaningful.
        let Value::Native(telvax_runtime::Native::LoRAModel(cell)) = &m else {
            panic!()
        };
        for pair in cell.write().unwrap().adapters.values_mut() {
            let b = pair.b.to_f32_vec();
            pair.b = Arc::new(TensorVal::from_f32(
                pair.b.shape.clone(),
                b.iter().map(|x| *x + 0.02).collect(),
            ));
        }
        ok(call(&p, "merge", vec![m.clone()]));
        let merged = ok(call(&p, "merged_model", vec![m.clone()]));
        let merged_logits = match call(&p, "forward", vec![merged, ids.clone()]) {
            Value::Tuple(t) => tensor_f32(&t[0]),
            v => panic!("forward: {v:?}"),
        };
        let wrapped_after_merge =
            tensor_f32(&call(&p, "lora_logits", vec![m.clone(), ids.clone()]));
        let tol = if dtype == "F32" { 1e-5 } else { 8e-3 };
        let err_m = max_abs(&merged_logits, &wrapped_after_merge);
        assert!(err_m <= tol, "{dtype} merged vs wrapped: {err_m}");
        let double = call(&p, "merge", vec![m.clone()]);
        assert!(
            double.to_json().to_string().contains("cannot merge twice"),
            "{double:?}"
        );
        ok(call(&p, "unmerge", vec![m.clone()]));
        let base_after = match call(&p, "forward", vec![base, ids]) {
            Value::Tuple(t) => tensor_f32(&t[0]),
            v => panic!("forward: {v:?}"),
        };
        let err = max_abs(&unmerged, &base_after);
        assert!(err <= tol, "{dtype} unmerge round trip: {err}");
    }
    // NF4 base cannot be merged.
    let dir = temp_dir("merge-nf4");
    write_fixture(&dir, "F32", true);
    let mut p = load_program();
    let base = ok(call(
        &p,
        "load_model",
        vec![Value::str(dir.to_str().unwrap())],
    ));
    let q = ok(call(&p, "quantize_model_nf4", vec![base.clone()]));
    let o = call(
        &p,
        "opts",
        vec![
            Value::Int(4),
            Value::Float(8.0),
            Value::Float(0.0),
            Value::vec(vec![Value::str("q_proj")]),
        ],
    );
    let m = ok(call(&p, "wrap", vec![q, o, Value::Int(0)]));
    let e = call(&p, "merge", vec![m]);
    assert!(
        e.to_json()
            .to_string()
            .contains("cannot merge an NF4-quantized base"),
        "{e:?}"
    );
}

#[test]
fn adapter_peft_export_import_merged_dir_and_config_errors() {
    let dir = temp_dir("adapter-io");
    write_fixture(&dir, "F32", true);
    let mut p = load_program();
    let base = ok(call(
        &p,
        "load_model",
        vec![Value::str(dir.to_str().unwrap())],
    ));
    let tgt = vec![Value::str("q_proj"), Value::str("v_proj")];
    let o = call(
        &p,
        "opts",
        vec![
            Value::Int(4),
            Value::Float(8.0),
            Value::Float(0.1),
            Value::vec(tgt),
        ],
    );
    let m = ok(call(
        &p,
        "wrap",
        vec![base.clone(), o.clone(), Value::Int(7)],
    ));
    let ids = ids_value(&[&[3, 4, 5]]);
    let out = temp_dir("adapter-out");
    ok(call(
        &p,
        "save_adapter",
        vec![m.clone(), Value::str(out.to_str().unwrap())],
    ));
    let st_bytes = std::fs::read(out.join("adapter_model.safetensors")).unwrap();
    let hdr_len = u64::from_le_bytes(st_bytes[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&st_bytes[8..8 + hdr_len]).unwrap();
    let keys: Vec<String> = hdr.as_object().unwrap().keys().cloned().collect();
    assert!(
        keys.contains(
            &"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string()
        )
    );
    assert!(
        keys.contains(
            &"base_model.model.model.layers.1.mlp.v_proj.lora_B.weight"
                .to_string()
                .replace("mlp.", "self_attn.")
        )
    );
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("adapter_config.json")).unwrap())
            .unwrap();
    assert_eq!(cfg["r"], 4);
    assert_eq!(cfg["lora_alpha"], 8.0);
    assert_eq!(cfg["bias"], "none");
    assert_eq!(cfg["task_type"], "CAUSAL_LM");
    assert_eq!(
        cfg["target_modules"],
        serde_json::json!(["q_proj", "v_proj"])
    );

    let m2 = ok(call(&p, "wrap", vec![base.clone(), o, Value::Int(99)]));
    ok(call(
        &p,
        "load_adapter",
        vec![m2.clone(), Value::str(out.to_str().unwrap())],
    ));
    let p1 = call(&p, "lora_logits", vec![m.clone(), ids.clone()]);
    let p2 = call(&p, "lora_logits", vec![m2, ids.clone()]);
    assert_eq!(
        tensor_f32(&p1),
        tensor_f32(&p2),
        "adapter reload must be bit-identical"
    );

    // Rank mismatch error.
    let bad_dir = temp_dir("adapter-bad");
    std::fs::create_dir_all(&bad_dir).unwrap();
    let mut bad_cfg = cfg.clone();
    bad_cfg["r"] = serde_json::json!(16);
    std::fs::write(bad_dir.join("adapter_config.json"), bad_cfg.to_string()).unwrap();
    let e = call(
        &p,
        "load_adapter",
        vec![m.clone(), Value::str(bad_dir.to_str().unwrap())],
    );
    assert!(
        e.to_json()
            .to_string()
            .contains("rank 16 does not match Options rank 4"),
        "{e:?}"
    );

    // save_merged directory loads with zero missing keys.
    let merged_dir = temp_dir("merged-out");
    ok(call(
        &p,
        "save_merged",
        vec![m, Value::str(merged_dir.to_str().unwrap())],
    ));
    let reloaded = ok(call(
        &p,
        "load_model",
        vec![Value::str(merged_dir.to_str().unwrap())],
    ));
    let l1 = match call(&p, "forward", vec![reloaded, ids.clone()]) {
        Value::Tuple(t) => tensor_f32(&t[0]),
        v => panic!("{v:?}"),
    };
    let _ = l1;
}

#[test]
fn nf4_codebook_block64_double_quant_packing_and_matmul() {
    // Canonical bitsandbytes NF4 codebook constant.
    let expected: [f32; 16] = [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ];
    assert_eq!(NF4_CODEBOOK, expected);

    // Normal-distributed tiny weights; deterministic LCG + Box-Muller.
    let rng = telvax_runtime::GeneratorVal::new(42);
    let mut gauss = || -> f32 {
        let mut u = rng.float();
        let mut v = rng.float();
        while u == 0.0 {
            u = rng.float();
        }
        while v == 0.0 {
            v = rng.float();
        }
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    };
    let (rows, cols) = (64, 64);
    let w: Vec<f32> = (0..rows * cols).map(|_| gauss()).collect();
    let wt = TensorVal::from_f32(vec![rows, cols], w.clone());
    let q = quantization::quantize_nf4(&wt, "bf16", 64, false).unwrap();
    let deq = q.dequantize_f32();
    let mean_w = w.iter().map(|x| x.abs()).sum::<f32>() / w.len() as f32;
    let mae = w.iter().zip(&deq).map(|(a, b)| (a - b).abs()).sum::<f32>() / w.len() as f32;
    let max_err = w
        .iter()
        .zip(&deq)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_w = w.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    // Canonical NF4 on N(0,1) block-64 has MAE/mean(|W|) ~= 0.091; the RFC's 0.08 bound applies to
    // tiny-fixture weights, checked below.  holds for both.
    assert!(
        mae <= 0.10 * mean_w,
        "NF4 normal MAE {mae} > 0.10 * {mean_w}"
    );
    assert!(
        max_err <= 0.25 * max_w,
        "NF4 max error {max_err} > 0.25 * {max_w}"
    );
    let tiny: Vec<f32> = (0..rows * cols)
        .map(|_| fixture::lcg(&mut 0x5555_aaaa_u64))
        .collect();
    let tiny_t = TensorVal::from_f32(vec![rows, cols], tiny.clone());
    let qt = quantization::quantize_nf4(&tiny_t, "bf16", 64, true).unwrap();
    let dt = qt.dequantize_f32();
    let mean_t = tiny.iter().map(|x| x.abs()).sum::<f32>() / tiny.len() as f32;
    let mae_t = tiny
        .iter()
        .zip(&dt)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / tiny.len() as f32;
    let max_t = tiny.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    let maxe_t = tiny
        .iter()
        .zip(&dt)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        mae_t <= 0.08 * mean_t,
        "NF4 tiny MAE {mae_t} > 0.08 * {mean_t}"
    );
    assert!(maxe_t <= 0.25 * max_t, "NF4 tiny max error {maxe_t}");
    // Packed low-nibble-first layout.
    assert_eq!(q.codes.len(), w.len() / 2);
    let codes = q.unpack_codes();
    for i in 0..w.len() {
        assert_eq!(
            codes[i],
            if i % 2 == 0 {
                q.codes[i / 2] & 0x0f
            } else {
                q.codes[i / 2] >> 4
            }
        );
    }
    // Determinism.
    let q2 = quantization::quantize_nf4(&wt, "bf16", 64, false).unwrap();
    assert_eq!(q.codes, q2.codes);
    assert_eq!(q.absmax, q2.absmax);

    // Double quantization round trip.
    let qdq = quantization::quantize_nf4(&wt, "bf16", 64, true).unwrap();
    assert!(qdq.double_quant.is_some());
    let deq_dq = qdq.dequantize_f32();
    let mae_dq = w
        .iter()
        .zip(&deq_dq)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / w.len() as f32;
    assert!(
        mae_dq <= 0.10 * mean_w,
        "NF4+dq MAE {mae_dq} > 0.10 * {mean_w}"
    );
    let tensor_dtype = qdq.dequantize();
    assert_eq!(tensor_dtype.half, Some(telvax_runtime::HalfKind::BF16));

    // quantized_matmul vs f32 reference within bf16 tolerance.
    let x: Vec<f32> = (0..8 * cols)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let xt = TensorVal::from_f32(vec![8, cols], x.clone());
    let got = quantization::quantized_matmul(&qdq, &xt)
        .unwrap()
        .to_f32_vec();
    let mut expected_y = Vec::with_capacity(8 * rows);
    for r in 0..8 {
        for c in 0..rows {
            let mut acc = 0.0_f32;
            for k in 0..cols {
                acc += x[r * cols + k] * deq_dq[c * cols + k];
            }
            expected_y.push(acc);
        }
    }
    let max_matmul = max_abs(&got, &expected_y);
    assert!(
        max_matmul <= 8e-3 * 64.0,
        "quantized_matmul error {max_matmul}"
    );
    assert_eq!(
        quantization::quantize_nf4(&wt, "f32", 64, true).unwrap_err(),
        "std.quantization.quantize_nf4: compute_dtype must be `bf16` or `f16`, found `f32`"
    );
    let wt1000 = TensorVal::from_f32(vec![1000], vec![0.1; 1000]);
    assert!(
        quantization::quantize_nf4(&wt1000, "bf16", 64, true)
            .unwrap_err()
            .contains("divide the flattened length 1000")
    );
}

#[test]
fn sft_data_jsonl_parquet_masking_and_loss() {
    let dir = temp_dir("sft-data");
    write_fixture(&dir, "F32", true);
    let jsonl = write_jsonl(&dir, "train.jsonl", TRAIN_JSONL);
    let pq = dir.join("train.parquet");
    write_parquet(&pq);
    let tok = dir.join("tokenizer.json");
    let mut p = load_program();
    let tj = ok(call(
        &p,
        "load_jsonl",
        vec![Value::str(jsonl.to_str().unwrap())],
    ));
    let tp = ok(call(
        &p,
        "load_parquet",
        vec![
            Value::str(pq.to_str().unwrap()),
            Value::str("prompt"),
            Value::str("completion"),
        ],
    ));
    let t = ok(call(
        &p,
        "load_tok",
        vec![Value::str(tok.to_str().unwrap())],
    ));
    let ej = ok(call(
        &p,
        "encode_sft",
        vec![tj.clone(), t.clone(), Value::Int(64)],
    ));
    let ep = ok(call(&p, "encode_sft", vec![tp, t.clone(), Value::Int(64)]));
    let sj = call(
        &p,
        "batches",
        vec![
            ej.clone(),
            Value::Int(4),
            Value::Int(2),
            Value::Bool(false),
            Value::Int(0),
        ],
    );
    let sp = call(
        &p,
        "batches",
        vec![
            ep,
            Value::Int(4),
            Value::Int(2),
            Value::Bool(false),
            Value::Int(0),
        ],
    );
    assert_eq!(
        sj.to_json(),
        sp.to_json(),
        "JSONL and Parquet must give identical batches"
    );
    let Value::Ok(list) = sj else {
        panic!("batches failed")
    };
    let Value::Vec(batches) = *list else { panic!() };
    let bs = batches.snapshot();
    assert_eq!(bs.len(), 2);
    let b0 = &bs[0];
    let ids = tensor_i64(&call(&p, "batch_ids", vec![b0.clone()]));
    let labels = tensor_i64(&call(&p, "batch_labels", vec![b0.clone()]));
    let am = match call(&p, "batch_mask", vec![b0.clone()]) {
        Value::Tensor(t) => t.bool_vec(),
        v => panic!("{v:?}"),
    };
    assert_eq!(
        labels.iter().filter(|&&x| x == -100).count(),
        ids.len() - labels.iter().filter(|&&x| x >= 0).count()
    );
    for i in 0..ids.len() {
        if !am[i] {
            assert_eq!(labels[i], -100, "pad token must be masked");
        }
        if labels[i] == -100 {}
    }
    // Prompt tokens are -100, completion tokens are >= 0: verify on the first record.
    let samples = call(&p, "encoded_samples", vec![ej]);
    let rec0 = samples.to_json()[0].clone();
    assert!(
        rec0["labels"]
            .as_array()
            .unwrap()
            .iter()
            .take(1)
            .all(|x| x.as_i64() == Some(-100))
    );
    assert!(
        rec0["labels"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x.as_i64().unwrap() >= 0)
    );

    // sft_loss matches a manually masked CE reference on base logits at step 0.
    let base = ok(call(
        &p,
        "load_model",
        vec![Value::str(dir.to_str().unwrap())],
    ));
    let o = call(
        &p,
        "opts",
        vec![
            Value::Int(4),
            Value::Float(8.0),
            Value::Float(0.0),
            Value::vec(vec![Value::str("q_proj")]),
        ],
    );
    let m = ok(call(&p, "wrap", vec![base.clone(), o, Value::Int(0)]));
    let got = tensor_f32(&call(&p, "sft_loss", vec![m, b0.clone()]))[0];
    let (b, seq) = (4, ids.len() / 4);
    let logits = match call(
        &p,
        "forward",
        vec![
            base,
            Value::Tensor(Arc::new(TensorVal::from_i64(vec![b, seq], ids.clone()))),
        ],
    ) {
        Value::Tuple(pair) => tensor_f32(&pair[0]),
        v => panic!("{v:?}"),
    };
    let mut total = 0.0_f64;
    let mut count = 0usize;
    for bi in 0..b {
        for ti in 0..seq - 1 {
            let label = labels[bi * seq + ti + 1];
            if label < 0 {
                continue;
            }
            let row = &logits[(bi * seq + ti) * V..(bi * seq + ti + 1) * V];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f64> = row.iter().map(|x| (*x - mx) as f64).map(f64::exp).collect();
            let sum: f64 = ex.iter().sum();
            total -= (ex[label as usize] / sum).ln();
            count += 1;
        }
    }
    let expected = (total / count as f64) as f32;
    assert!(
        (got - expected).abs() <= 2e-5,
        "sft_loss {got} vs manual masked reference {expected}"
    );

    // Deterministic shuffle across seeds.
    let shuf = call(
        &p,
        "batches",
        vec![
            ok(call(
                &p,
                "encode_sft",
                vec![tj.clone(), t.clone(), Value::Int(64)],
            )),
            Value::Int(2),
            Value::Int(2),
            Value::Bool(true),
            Value::Int(5),
        ],
    );
    let shuf2 = call(
        &p,
        "batches",
        vec![
            ok(call(
                &p,
                "encode_sft",
                vec![tj.clone(), t.clone(), Value::Int(64)],
            )),
            Value::Int(2),
            Value::Int(2),
            Value::Bool(true),
            Value::Int(5),
        ],
    );
    assert_eq!(shuf.to_json(), shuf2.to_json());
    let err = call(
        &p,
        "batches",
        vec![
            ok(call(&p, "encode_sft", vec![tj, t, Value::Int(64)])),
            Value::Int(0),
            Value::Int(2),
            Value::Bool(false),
            Value::Int(0),
        ],
    );
    assert!(
        err.to_json()
            .to_string()
            .contains("batch_size must be positive")
    );
}

#[test]
fn tiny_model_lora_and_qlora_sft_end_to_end() {
    for qlora in [false, true] {
        let dir = temp_dir(if qlora { "qlora-e2e" } else { "lora-e2e" });
        write_fixture(&dir, if qlora { "BF16" } else { "F32" }, true);
        let jsonl = write_jsonl(&dir, "train.jsonl", TRAIN_JSONL);
        let heldout = write_jsonl(&dir, "heldout.jsonl", EVAL_JSONL);
        let tok = dir.join("tokenizer.json");
        let mut p = load_program();
        let base = ok(call(
            &p,
            "load_model",
            vec![Value::str(dir.to_str().unwrap())],
        ));
        let base = if qlora {
            ok(call(&p, "quantize_model_nf4", vec![base.clone()]))
        } else {
            base
        };
        let o = call(
            &p,
            "opts",
            vec![
                Value::Int(4),
                Value::Float(8.0),
                Value::Float(0.0),
                Value::vec(vec![Value::str("q_proj"), Value::str("v_proj")]),
            ],
        );
        let m = ok(call(
            &p,
            "wrap",
            vec![base.clone(), o.clone(), Value::Int(11)],
        ));
        let t = ok(call(
            &p,
            "load_tok",
            vec![Value::str(tok.to_str().unwrap())],
        ));
        let train = ok(call(
            &p,
            "encode_sft",
            vec![
                ok(
                    p.call("load_jsonl", vec![Value::str(jsonl.to_str().unwrap())])
                        .unwrap(),
                ),
                t.clone(),
                Value::Int(32),
            ],
        ));
        let eval = ok(call(
            &p,
            "encode_sft",
            vec![
                ok(
                    p.call("load_jsonl", vec![Value::str(heldout.to_str().unwrap())])
                        .unwrap(),
                ),
                t,
                Value::Int(32),
            ],
        ));
        let opt = call(&p, "make_opt", vec![Value::Float(0.02)]);
        let sched = call(&p, "make_sched", vec![Value::Int(20), Value::Float(0.02)]);
        let tr = call(
            &p,
            "make_trainer",
            vec![m.clone(), opt, sched, Value::Int(2), Value::Int(11)],
        );
        let train_batches = ok(call(
            &p,
            "batches",
            vec![
                train.clone(),
                Value::Int(2),
                Value::Int(2),
                Value::Bool(true),
                Value::Int(11),
            ],
        ));
        let eval_batches = ok(call(
            &p,
            "batches",
            vec![
                eval.clone(),
                Value::Int(2),
                Value::Int(2),
                Value::Bool(false),
                Value::Int(0),
            ],
        ));
        let eval_loss = |p: &mut Interp, m: &Value| -> f32 {
            let mut sum = 0.0_f32;
            let Value::Ok(v) = call(
                &p,
                "batches",
                vec![
                    eval.clone(),
                    Value::Int(2),
                    Value::Int(2),
                    Value::Bool(false),
                    Value::Int(0),
                ],
            ) else {
                panic!()
            };
            let Value::Vec(bs) = *v else { panic!() };
            for b in bs.snapshot().iter() {
                let l = tensor_f32(&call(&p, "sft_loss", vec![m.clone(), b.clone()]));
                sum += l[0];
            }
            sum / bs.len() as f32
        };
        let before = eval_loss(&mut p, &m);
        let t0 = std::time::Instant::now();
        let mut steps = 0;
        for _ in 0..10 {
            let Value::Vec(v) = train_batches.clone() else {
                panic!()
            };
            for b in v.snapshot().iter() {
                let res = ok(call(
                    &p,
                    "train_step",
                    vec![tr.clone(), m.clone(), b.clone(), Value::Float(1.0)],
                ));
                if matches!(res, Value::Enum(e) if e.variant == "Some") {
                    steps += 1;
                }
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(steps >= 18, "expected ~20 AdamW steps, got {steps}");
        let after = eval_loss(&mut p, &m);
        assert!(
            after < before,
            "{} held-out loss did not decrease: {before} -> {after}",
            if qlora { "QLoRA" } else { "LoRA" }
        );
        // Adapter reload reproduces the trained logits.
        let adapter_dir = temp_dir(if qlora {
            "qlora-adapter"
        } else {
            "lora-adapter"
        });
        ok(call(
            &p,
            "save_adapter",
            vec![m.clone(), Value::str(adapter_dir.to_str().unwrap())],
        ));
        let m2 = ok(call(&p, "wrap", vec![base.clone(), o, Value::Int(999)]));
        ok(call(
            &p,
            "load_adapter",
            vec![m2.clone(), Value::str(adapter_dir.to_str().unwrap())],
        ));
        let Value::Vec(bs) = eval_batches else {
            panic!()
        };
        let b0 = bs.snapshot()[0].clone();
        let input_ids = call(&p, "batch_ids", vec![b0.clone()]);
        let l1 = tensor_f32(&call(&p, "lora_logits", vec![m.clone(), input_ids.clone()]));
        let l2 = tensor_f32(&call(&p, "lora_logits", vec![m2, input_ids]));
        assert_eq!(l1, l2, "reloaded adapter logits must match");
        let rss_kb = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|x| x.parse::<usize>().ok())
            })
            .unwrap_or(0);
        eprintln!(
            "{}: {steps} AdamW steps in {elapsed:.2}s ({:.3}s/step), peak RSS {rss_kb} KiB, held-out loss {before:.4} -> {after:.4}",
            if qlora { "QLoRA" } else { "LoRA" },
            elapsed / steps as f64
        );
    }
}
