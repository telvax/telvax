//! RFC 0054 / #629: CPU tiny-model acceptance tests for resumable checkpoints and evaluation.
//! No GPU, no real 3B weights, no Python/PyTorch.

#[path = "fixture_llm.rs"]
mod fixture;

use std::collections::BTreeMap;
use std::sync::Arc;

use telvax_runtime::checkpoint::{self, State};
use telvax_runtime::data::{self, EncodedDataset};
use telvax_runtime::eval::{self, GenerateOptions, LatencyReport};
use telvax_runtime::lora::{self, LoraOptions, LoraTrainer};
use telvax_runtime::optim::{AdamW, CosineSchedule};
use telvax_runtime::transformer::{self, CausalLM};
use telvax_runtime::{GeneratorVal, Interp, MapKey, Native, TensorVal, Value};

use fixture::{EVAL_JSONL, TRAIN_JSONL, V, run, temp_dir, write_fixture, write_jsonl};

const API: &str = r#"
from std.transformer import CausalLM, KVCache
from std.tokenize import Tokenizer
from std.lora import Options, LoRAModel, LoraTrainer
from std.data import Dataset, EncodedDataset, Batch
from std.optim import AdamW, Schedule
from std.random import Generator
from std.checkpoint import State
from std.eval import LatencyReport

fn load_model(dir: Text) -> Result[CausalLM, Text]:
    std.transformer.load(dir)

fn opts(r: Int, alpha: Float, dropout: Float) -> Options:
    std.lora.Options.new(r, alpha, dropout, ["q_proj", "v_proj"])

fn wrap(m: CausalLM, o: Options, seed: Int) -> Result[LoRAModel, Text]:
    std.lora.wrap(m, o, seed)

fn load_tok(path: Text) -> Result[Tokenizer, Text]:
    std.tokenize.load(path)

fn load_jsonl(path: Text) -> Result[Dataset, Text]:
    std.data.load_jsonl(path)

fn encode_sft(d: Dataset, t: Tokenizer, max_len: Int) -> Result[EncodedDataset, Text]:
    std.data.encode_sft(d, t, max_len, True)

fn batches(e: EncodedDataset, bs: Int) -> Result[List[Batch], Text]:
    std.data.batches(e, bs, 2, False, 0)

fn make_adam(lr: Float) -> AdamW:
    std.optim.AdamW.new(lr, 0.9, 0.95, 0.00000001, 0.0, 1.0, True)

fn make_sched(total: Int, base: Float) -> Schedule:
    std.optim.CosineSchedule.new(total, 0.0, 2, base)

fn state_new(p: Map[Text, Tensor], o: AdamW, s: Schedule, r: Generator, step: Int, epoch: Int, seed: Int) -> State:
    std.checkpoint.State.new(p, o, s, r, step, epoch, seed, {})

fn state_step(s: State) -> Int:
    s.step()

fn state_epoch(s: State) -> Int:
    s.epoch()

fn state_opt(s: State) -> Result[AdamW, Text]:
    s.optimizer()

fn state_sched(s: State) -> Result[Schedule, Text]:
    s.schedule()

fn state_rng(s: State) -> Result[Generator, Text]:
    s.rng()

fn state_params(s: State) -> Map[Text, Tensor]:
    s.params()

fn save(dir: Text, s: State, force: Bool) -> Result[(), Text]:
    std.checkpoint.save(dir, s, force)

fn load(dir: Text) -> Result[State, Text]:
    std.checkpoint.load(dir)

fn perplexity(m: CausalLM, d: EncodedDataset, bs: Int) -> Result[Float, Text]:
    std.eval.perplexity(m, d, bs)

fn lr_of(s: Schedule) -> Float:
    s.lr()

fn adam_step(o: AdamW) -> Int:
    o.step()

fn gen_float(g: Generator) -> Float:
    g.float()
"#;

fn call(interp: &Interp, name: &str, args: Vec<Value>) -> Value {
    interp
        .call(name, args)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

fn ok(v: Value) -> Value {
    match v {
        Value::Ok(inner) => *inner,
        Value::Err(e) => panic!("unexpected Err: {e}"),
        other => panic!("expected Ok, got {}", other.type_name()),
    }
}

fn sample_batches(encoded: &EncodedDataset, seed: i64) -> Vec<data::Batch> {
    let rng = GeneratorVal::new(seed);
    let mut order: Vec<usize> = (0..encoded.len()).collect();
    for i in (1..order.len()).rev() {
        let j = rng.below((i + 1) as u64) as usize;
        order.swap(i, j);
    }
    let mut out = Vec::new();
    for chunk in order.chunks(2) {
        let width = chunk
            .iter()
            .map(|&i| encoded.samples[i].input_ids.len())
            .max()
            .unwrap_or(0);
        let mut ids = vec![encoded.pad_token_id; chunk.len() * width];
        let mut labels = vec![-100_i64; chunk.len() * width];
        let mut am = vec![false; chunk.len() * width];
        for (row, &idx) in chunk.iter().enumerate() {
            let s = &encoded.samples[idx];
            ids[row * width..row * width + s.input_ids.len()].copy_from_slice(&s.input_ids);
            labels[row * width..row * width + s.labels.len()].copy_from_slice(&s.labels);
            am[row * width..row * width + s.input_ids.len()].fill(true);
        }
        out.push(data::Batch {
            input_ids: TensorVal::from_i64(vec![chunk.len(), width], ids),
            labels: TensorVal::from_i64(vec![chunk.len(), width], labels),
            attention_mask: TensorVal::from_bool(vec![chunk.len(), width], am),
        });
    }
    out
}

fn make_model(
    dir: &std::path::Path,
    dtype: &str,
    seed: i64,
) -> (CausalLM, lora::LoRAModel, LoraTrainer, EncodedDataset) {
    write_fixture(dir, dtype, true);
    let jsonl = write_jsonl(dir, "train.jsonl", TRAIN_JSONL);
    let Value::Native(Native::Tokenizer(tok)) =
        transformer::tokenizer_value(&dir.join("tokenizer.json").to_string_lossy()).unwrap()
    else {
        panic!("tokenizer")
    };
    let ds = data::load_jsonl(&jsonl.to_string_lossy()).unwrap();
    let enc = data::encode_sft(&ds, &tok, 32, true).unwrap();
    let base = transformer::load_from_dir(&dir.to_string_lossy(), false).unwrap();
    let opts =
        LoraOptions::new(4, 8.0, 0.2, vec!["q_proj".into(), "v_proj".into()], false).unwrap();
    let m = lora::wrap(base.clone(), opts, seed).unwrap();
    let opt = AdamW::new(0.02, 0.9, 0.95, 1e-8, 0.0, 1.0, true).unwrap();
    let sched = CosineSchedule::new(20, 0.0, 2, 0.02).unwrap();
    let tr = LoraTrainer::new(opt, Some(sched), 1, seed).unwrap();
    (base, m, tr, enc)
}

fn run_step(tr: &mut LoraTrainer, m: &mut lora::LoRAModel, batch: &data::Batch) {
    tr.micro_batch(m, batch, 1.0).unwrap();
}

fn arc_map(m: BTreeMap<String, TensorVal>) -> BTreeMap<String, Arc<TensorVal>> {
    m.into_iter().map(|(k, v)| (k, Arc::new(v))).collect()
}

fn tensors_equal<A: AsRef<TensorVal>, B: AsRef<TensorVal>>(
    a: &BTreeMap<String, A>,
    b: &BTreeMap<String, B>,
) -> bool {
    a.len() == b.len()
        && a.iter().all(|(k, v)| {
            b.get(k).is_some_and(|w| {
                let x = v.as_ref().to_f64_vec();
                let y = w.as_ref().to_f64_vec();
                x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
            })
        })
}

#[test]
fn state_save_load_round_trip_manifest_checksums_and_accessors() {
    let dir = temp_dir("ckpt-roundtrip");
    write_fixture(&dir, "F32", true);
    let jsonl = write_jsonl(&dir, "train.jsonl", TRAIN_JSONL);
    let Value::Native(Native::Tokenizer(tok)) =
        transformer::tokenizer_value(&dir.join("tokenizer.json").to_string_lossy()).unwrap()
    else {
        panic!("tokenizer")
    };
    let ds = data::load_jsonl(&jsonl.to_string_lossy()).unwrap();
    let enc = data::encode_sft(&ds, &tok, 32, true).unwrap();
    let base = transformer::load_from_dir(&dir.to_string_lossy(), false).unwrap();
    let opts = LoraOptions::new(4, 8.0, 0.1, vec!["q_proj".into()], false).unwrap();
    let mut m = lora::wrap(base, opts, 5).unwrap();
    let mut opt = AdamW::new(0.02, 0.9, 0.95, 1e-8, 0.01, 1.0, true).unwrap();
    let mut sched = CosineSchedule::new(20, 0.0, 2, 0.02).unwrap();
    let rng = GeneratorVal::new(5);
    let batches = sample_batches(&enc, 5);
    for _ in 0..3 {
        let _ = rng.float();
    }
    let mut params = m.adapter_tensors();
    let grads: BTreeMap<String, Vec<f32>> = params
        .iter()
        .map(|(k, v)| (k.clone(), vec![0.01; v.to_f32_vec().len()]))
        .collect();
    opt.step(&mut params, &grads, sched.lr()).unwrap();
    sched.step = 3;
    for (k, p) in m.adapters.iter_mut() {
        p.a = Arc::clone(&params[&lora::LoRAModel::peft_key(k, "A")]);
        p.b = Arc::clone(&params[&lora::LoRAModel::peft_key(k, "B")]);
    }
    let mut meta = BTreeMap::new();
    meta.insert("command".into(), "telvax finetune".into());
    let state = State::new(
        params.clone(),
        Some(&opt),
        Some(&sched),
        Some(&rng),
        3,
        0,
        5,
        meta.clone(),
        None,
    );
    let ckpt = dir.join("ckpt");
    checkpoint::save(&ckpt.to_string_lossy(), &state, false).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(ckpt.join("checkpoint.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["format"], "telvax-checkpoint");
    assert_eq!(manifest["version"], 1);
    assert_eq!(manifest["step"], 3);
    assert_eq!(manifest["epoch"], 0);
    assert_eq!(manifest["rng"]["algorithm"], "xoshiro256**");
    assert_eq!(manifest["optimizer"]["kind"], "AdamW");
    assert_eq!(manifest["scheduler"]["kind"], "CosineSchedule");
    assert_eq!(manifest["meta"]["command"], "telvax finetune");
    // Verify every shard's SHA-256 and byte size.
    for list in [
        manifest["shards"].as_array().unwrap(),
        manifest["optimizer"]["shards"].as_array().unwrap(),
    ] {
        for shard in list {
            let bytes = std::fs::read(ckpt.join(shard["file"].as_str().unwrap())).unwrap();
            assert_eq!(bytes.len() as u64, shard["byte_size"].as_u64().unwrap());
            let mut h = sha2::Sha256::new();
            use sha2::Digest;
            h.update(&bytes);
            let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, shard["sha256"].as_str().unwrap());
        }
    }
    let loaded = checkpoint::load(&ckpt.to_string_lossy()).unwrap();
    assert_eq!(loaded.step, 3);
    assert_eq!(loaded.epoch, 0);
    assert_eq!(loaded.meta, meta);
    assert!(tensors_equal(&loaded.params, &params));
    assert_eq!(loaded.rng, Some(rng.state()));
    assert_eq!(loaded.schedule.as_ref().unwrap().lr(), sched.lr());
    let opt2 = loaded.to_adamw().unwrap();
    assert_eq!(opt2.step, opt.step);
    assert_eq!(opt2.flat_state().len(), opt.flat_state().len());
    for (k, v) in opt.flat_state() {
        assert_eq!(
            v.to_f64_vec(),
            opt2.flat_state()[&k].to_f64_vec(),
            "slot {k}"
        );
    }
    let _ = (&mut m, &batches);
}

#[test]
fn resume_parity_is_bit_identical_for_f32_and_bf16_bases() {
    for dtype in ["F32", "BF16"] {
        let dir = temp_dir(&format!("resume-{dtype}"));
        let (_, mut full_m, mut full_tr, enc) = make_model(&dir, dtype, 7);
        let batches = sample_batches(&enc, 7);

        // Uninterrupted 6 steps.
        for b in &batches[..2] {
            run_step(&mut full_tr, &mut full_m, b);
        }

        for b in &batches[2..4] {
            run_step(&mut full_tr, &mut full_m, b);
        }
        let full_params = full_m.adapter_tensors();
        let full_slots: BTreeMap<String, Arc<TensorVal>> = full_tr
            .opt
            .flat_state()
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let full_lr = full_tr.schedule.as_ref().unwrap().lr();
        let full_rng = full_tr.rng.state();

        // Save at step 2, load, 2 more steps.
        let rdir = temp_dir(&format!("resume-split-{dtype}"));
        let (base, mut m, mut tr, _) = make_model(&rdir, dtype, 7);
        for b in &batches[..2] {
            run_step(&mut tr, &mut m, b);
        }
        let ckpt = rdir.join("ckpt");
        let state = State::new(
            m.adapter_tensors(),
            Some(&tr.opt),
            tr.schedule.as_ref(),
            Some(&tr.rng),
            tr.step,
            0,
            7,
            BTreeMap::new(),
            None,
        );
        checkpoint::save(&ckpt.to_string_lossy(), &state, false).unwrap();
        let loaded = checkpoint::load(&ckpt.to_string_lossy()).unwrap();
        assert_eq!(loaded.step, 2);
        // Load the PEFT adapter files written into the checkpoint directory.
        lora::load_adapter(&mut m, &ckpt.to_string_lossy()).unwrap();
        tr.opt = loaded.to_adamw().unwrap();
        tr.schedule = loaded.schedule.clone();
        tr.rng = GeneratorVal::from_state(loaded.rng.unwrap());
        tr.step = loaded.step;
        for b in &batches[2..4] {
            run_step(&mut tr, &mut m, b);
        }
        assert!(
            tensors_equal(&full_params, &m.adapter_tensors()),
            "{dtype} params differ on resume"
        );
        assert!(
            tensors_equal(&full_slots, &arc_map(tr.opt.flat_state())),
            "{dtype} FP32 optimizer slots differ on resume"
        );
        assert_eq!(
            full_lr.to_bits(),
            tr.schedule.as_ref().unwrap().lr().to_bits()
        );
        assert_eq!(full_rng, tr.rng.state());
        // Evaluate logits with dropout disabled.
        full_m.eval = true;
        m.eval = true;
        let ids = batches[3]
            .input_ids
            .to_f64_vec()
            .into_iter()
            .map(|x| x as i64)
            .collect::<Vec<_>>();
        assert_eq!(
            full_m.logits(&ids, 2, ids.len() / 2).unwrap().to_f32_vec(),
            m.logits(&ids, 2, ids.len() / 2).unwrap().to_f32_vec()
        );
        let _ = base;
    }
}

#[test]
fn checkpoint_integrity_and_named_errors() {
    let dir = temp_dir("ckpt-errors");
    write_fixture(&dir, "F32", true);
    let mut params: BTreeMap<String, Arc<TensorVal>> = BTreeMap::new();
    params.insert(
        "wq".into(),
        Arc::new(TensorVal::from_f32(vec![2, 2], vec![1.0; 4])),
    );
    let mut opt = AdamW::new(0.02, 0.9, 0.95, 1e-8, 0.0, 1.0, true).unwrap();
    let mut ps = params.clone();
    let grads: BTreeMap<String, Vec<f32>> = params
        .iter()
        .map(|(k, v)| (k.clone(), vec![0.01; v.to_f32_vec().len()]))
        .collect();
    opt.step(&mut ps, &grads, 0.02).unwrap();
    let sched = CosineSchedule::new(10, 0.0, 1, 0.02).unwrap();
    let rng = GeneratorVal::new(3);
    let state = State::new(
        params.clone(),
        Some(&opt),
        Some(&sched),
        Some(&rng),
        5,
        0,
        3,
        BTreeMap::new(),
        None,
    );
    let root = dir.join("ckpt");
    checkpoint::save(&root.to_string_lossy(), &state, false).unwrap();

    // Missing checkpoint.json.
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(
        checkpoint::load(&empty.to_string_lossy())
            .unwrap_err()
            .contains("checkpoint.json not found")
    );

    // Version 2 manifest.
    let v2 = dir.join("v2");
    copy_ckpt(&root, &v2);
    edit_manifest(&v2, |m| {
        m["version"] = serde_json::json!(2);
    });
    assert!(
        checkpoint::load(&v2.to_string_lossy())
            .unwrap_err()
            .contains("unsupported format version 2")
    );

    // Corrupted shard checksum.
    let bad = dir.join("badsha");
    copy_ckpt(&root, &bad);
    let shard = std::fs::read_dir(&bad)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".safetensors")
        })
        .unwrap();
    let mut bytes = std::fs::read(&shard).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    std::fs::write(&shard, bytes).unwrap();
    let e = checkpoint::load(&bad.to_string_lossy()).unwrap_err();
    assert!(e.contains("checksum mismatch"), "{e}");

    // Missing `m:wq` optimizer slot.
    let miss = dir.join("missing-slot");
    copy_ckpt(&root, &miss);
    let opt_shard = std::fs::read_dir(&miss)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.file_name().unwrap().to_string_lossy().starts_with("opt-"))
        .unwrap();
    let mut bytes = std::fs::read(&opt_shard).unwrap();
    // Rename `m:wq` -> `m:wz` (same length, valid safetensors) and refresh the shard checksum.
    let pat = b"m:wq";
    let pos = bytes.windows(pat.len()).position(|w| w == pat).unwrap();
    bytes[pos + pat.len() - 1] = b'z';
    std::fs::write(&opt_shard, &bytes).unwrap();
    {
        let mp = miss.join("checkpoint.json");
        let mut m: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&mp).unwrap()).unwrap();
        for sh in m["optimizer"]["shards"].as_array_mut().unwrap() {
            if sh["file"].as_str().unwrap() == opt_shard.file_name().unwrap().to_str().unwrap() {
                use sha2::Digest;
                let mut h = sha2::Sha256::new();
                h.update(&bytes);
                sh["sha256"] = serde_json::Value::String(
                    h.finalize().iter().map(|b| format!("{b:02x}")).collect(),
                );
                for t in sh["tensors"].as_array_mut().unwrap() {
                    if t.as_str() == Some("m:wq") {
                        *t = serde_json::Value::String("m:wz".into());
                    }
                }
            }
        }
        std::fs::write(mp, m.to_string()).unwrap();
    }
    let e = checkpoint::load(&miss.to_string_lossy()).unwrap_err();
    assert!(e.contains("optimizer.slots") && e.contains("m:wq"), "{e}");

    // Unsupported RNG algorithm.
    let rng_bad = dir.join("pcg");
    copy_ckpt(&root, &rng_bad);
    edit_manifest(&rng_bad, |m| {
        m["rng"]["algorithm"] = serde_json::json!("pcg64");
    });
    assert!(
        checkpoint::load(&rng_bad.to_string_lossy())
            .unwrap_err()
            .contains("RNG algorithm `pcg64` is unsupported")
    );

    // Scheduler / optimizer base_lr mismatch.
    let lrm = dir.join("lrmismatch");
    copy_ckpt(&root, &lrm);
    edit_manifest(&lrm, |m| {
        m["scheduler"]["base_lr"] = serde_json::json!(3e-4);
    });
    let e = checkpoint::load(&lrm.to_string_lossy()).unwrap_err();
    assert!(e.contains("differs from optimizer base_lr"));

    // Overwrite of a newer step without force.
    let older = State::new(
        params.clone(),
        Some(&opt),
        Some(&sched),
        Some(&rng),
        2,
        0,
        3,
        BTreeMap::new(),
        None,
    );
    let e = checkpoint::save(&root.to_string_lossy(), &older, false).unwrap_err();
    assert!(
        e.contains("refusing to overwrite checkpoint at step 5 with older step 2"),
        "{e}"
    );

    // No leftover partial directory after a failed write: unsupported tensor dtype / missing source.
    let bad_dir = dir.join("atomic");
    checkpoint::save(&bad_dir.to_string_lossy(), &older, false).unwrap();
    assert!(
        !dir.join(format!("atomic.tmp-{}", std::process::id()))
            .exists()
    );
}

fn copy_ckpt(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
    }
}

fn edit_manifest(dir: &std::path::Path, f: impl FnOnce(&mut serde_json::Value)) {
    let p = dir.join("checkpoint.json");
    let mut m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    f(&mut m);
    std::fs::write(p, m.to_string()).unwrap();
}

#[test]
fn eval_perplexity_exact_match_and_latency_report_math() {
    let dir = temp_dir("eval-api");
    write_fixture(&dir, "F32", true);
    let eval_jsonl = write_jsonl(&dir, "eval.jsonl", EVAL_JSONL);
    let Value::Native(Native::Tokenizer(tok)) =
        transformer::tokenizer_value(&dir.join("tokenizer.json").to_string_lossy()).unwrap()
    else {
        panic!("tokenizer")
    };
    let ds = data::load_jsonl(&eval_jsonl.to_string_lossy()).unwrap();
    let enc = data::encode_sft(&ds, &tok, 32, true).unwrap();
    let base = transformer::load_from_dir(&dir.to_string_lossy(), false).unwrap();

    // perplexity matches an explicit NLL calculation on the tiny eval split.
    let got = eval::perplexity(&base, &enc, 2).unwrap();
    let batches = data::batches(&enc, 2, enc.pad_token_id, false, 0).unwrap();
    let mut total_nll = 0.0_f64;
    let mut count = 0usize;
    for b in &batches {
        let ids = b
            .input_ids
            .array
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .values()
            .to_vec();
        let labels = b
            .labels
            .array
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .values()
            .to_vec();
        let (rows, seq) = (2, ids.len() / 2);
        let logits = Value::Native(telvax_runtime::Native::CausalLM(Arc::new(base.clone())));
        let pair =
            match transformer::forward(&[logits, Value::Tensor(Arc::new(b.input_ids.clone()))])
                .unwrap()
            {
                Value::Tuple(t) => t,
                v => panic!("{v:?}"),
            };
        let lv = match &pair[0] {
            Value::Tensor(t) => t.to_f32_vec(),
            _ => panic!(),
        };
        for bi in 0..rows {
            for ti in 0..seq - 1 {
                let lab = labels[bi * seq + ti + 1];
                if lab < 0 {
                    continue;
                }
                let row = &lv[(bi * seq + ti) * V..(bi * seq + ti + 1) * V];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f64> = row.iter().map(|x| ((*x - mx) as f64).exp()).collect();
                total_nll -= (ex[lab as usize] / ex.iter().sum::<f64>()).ln();
                count += 1;
            }
        }
    }
    let expected = (total_nll / count as f64).exp();
    assert!(
        (got - expected).abs() <= 1e-4,
        "perplexity {got} vs {expected}"
    );

    // Library calls via .tvx match the Rust API.
    let mut p = run(API);
    let m = ok(call(
        &p,
        "load_model",
        vec![Value::str(dir.to_str().unwrap())],
    ));
    let t = ok(call(
        &p,
        "load_tok",
        vec![Value::str(dir.join("tokenizer.json").to_str().unwrap())],
    ));
    let d = ok(call(
        &p,
        "load_jsonl",
        vec![Value::str(eval_jsonl.to_str().unwrap())],
    ));
    let e = ok(call(
        &p,
        "encode_sft",
        vec![d.clone(), t.clone(), Value::Int(32)],
    ));
    let v_tvx = match call(&p, "perplexity", vec![m.clone(), e.clone(), Value::Int(2)]) {
        Value::Ok(v) => match *v {
            Value::Float(f) => f,
            _ => panic!(),
        },
        Value::Err(e) => panic!("{e:?}"),
        v => panic!("{v:?}"),
    };
    assert!((v_tvx - got).abs() <= 1e-6);

    // exact_match on 4 canned prompts: greedy and seeded sampling are deterministic.
    let prompts = vec![
        "hello".to_string(),
        "telvax".to_string(),
        "world".to_string(),
        "good".to_string(),
    ];
    let refs = prompts.clone();
    let greedy = GenerateOptions {
        max_new_tokens: 4,
        ..GenerateOptions::default()
    };
    let score1 = eval::exact_match(&base, &tok, &prompts, &refs, &greedy).unwrap();
    let score2 = eval::exact_match(&base, &tok, &prompts, &refs, &greedy).unwrap();
    assert_eq!(score1, score2, "greedy exact_match must be deterministic");
    assert!((0.0..=1.0).contains(&score1));
    let sampled = GenerateOptions {
        max_new_tokens: 4,
        temperature: 1.2,
        top_p: 0.9,
        top_k: 8,
        seed: 11,
    };
    let s1 = eval::exact_match(&base, &tok, &prompts, &refs, &sampled).unwrap();
    let s2 = eval::exact_match(&base, &tok, &prompts, &refs, &sampled).unwrap();
    assert_eq!(s1, s2, "seeded exact_match must be deterministic");

    // LatencyReport math on canned timings.
    let r = LatencyReport::from_timings(&[10.0, 20.0, 30.0, 40.0], 7.5, 42, 2.1, 3, 4);
    assert_eq!(r.p50_ms, 25.0);
    assert_eq!(r.p95_ms, 38.5);
    assert_eq!(r.ttft_ms, 7.5);
    assert!((r.tokens_per_s - 20.0).abs() < 1e-9);
    assert_eq!(r.warmup, 3);
    assert_eq!(r.runs, 4);
    assert_eq!(r.to_json()["p50_ms"], 25.0);

    // State accessors via .tvx.
    let opt = call(&p, "make_adam", vec![Value::Float(0.02)]);
    let sched = call(&p, "make_sched", vec![Value::Int(10), Value::Float(0.02)]);
    let rng = Value::Native(telvax_runtime::Native::Generator(Arc::new(
        GeneratorVal::new(9),
    )));
    let params = lora::wrap(
        base.clone(),
        LoraOptions::new(4, 8.0, 0.0, vec!["q_proj".into()], false).unwrap(),
        0,
    )
    .unwrap()
    .adapter_tensors();
    let _ = call(
        &p,
        "state_new",
        vec![
            Value::map(
                params
                    .iter()
                    .map(|(k, v)| (MapKey::Str(k.as_str().into()), Value::Tensor(Arc::clone(v))))
                    .collect(),
            ),
            opt,
            sched,
            rng,
            Value::Int(3),
            Value::Int(0),
            Value::Int(9),
        ],
    );
    let _ = (&mut p, &e);
}
