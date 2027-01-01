//! Versioned, integrity-checked resumable training checkpoints (RFC 0054 §1 and §2).
//!
//! A checkpoint directory is written to `<dir>.tmp-<pid>`, fsynced and renamed atomically.
//! Shards are assigned deterministically in sorted key order with a 2 GiB default maximum, and
//! every shard records its byte size and SHA-256 in `checkpoint.json`.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Map as JsonMap, Value as Json};
use sha2::{Digest, Sha256};

use crate::RuntimeError;
use crate::optim::{AdamW, CosineSchedule};
use crate::safetensors_hf;
use crate::value::{GeneratorVal, HalfKind, MapKey, Native, TensorVal, Value};

const CKPT: &str = "std.checkpoint";
const FORMAT: &str = "telvax-checkpoint";
const VERSION: u64 = 1;
/// 2 GiB default maximum shard size.
pub const MAX_SHARD_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct OptimizerSnapshot {
    pub kind: String,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub loss_scale: f64,
    pub master_weights: bool,
    pub base_lr: f64,
    pub step: u64,
    pub slots: BTreeMap<String, Arc<TensorVal>>,
}

#[derive(Debug, Clone)]
pub struct State {
    pub params: BTreeMap<String, Arc<TensorVal>>,
    pub optimizer: Option<OptimizerSnapshot>,
    pub schedule: Option<CosineSchedule>,
    pub rng: Option<[u64; 4]>,
    pub step: i64,
    pub epoch: i64,
    pub seed: i64,
    pub meta: BTreeMap<String, String>,
    pub dtype: String,
    pub adapter_config: Option<Json>,
}

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn tensor_bytes(t: &TensorVal) -> usize {
    let n: usize = t.shape.iter().product();
    match t.half {
        Some(_) => n * 2,
        None => match t.dtype() {
            &arrow::datatypes::DataType::Float64 | &arrow::datatypes::DataType::Int64 => n * 8,
            &arrow::datatypes::DataType::Boolean => n,
            _ => n * 4,
        },
    }
}

#[allow(clippy::match_ref_pats)]
fn dtype_name(t: &TensorVal) -> &'static str {
    match t.half {
        Some(HalfKind::BF16) => "BF16",
        Some(HalfKind::F16) => "F16",
        None => match t.dtype() {
            &arrow::datatypes::DataType::Float64 => "F64",
            &arrow::datatypes::DataType::Int64 => "I64",
            &arrow::datatypes::DataType::Int32 => "I32",
            &arrow::datatypes::DataType::Boolean => "BOOL",
            &arrow::datatypes::DataType::Float32 => "F32",
            _ => "F32",
        },
    }
}

fn dominant_dtype(params: &BTreeMap<String, Arc<TensorVal>>) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for t in params.values() {
        *counts.entry(dtype_name(t)).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map(|(d, _)| d.to_ascii_lowercase())
        .unwrap_or_else(|| "f32".into())
}

impl State {
    /// Pure snapshot: later mutations of the optimizer or RNG do not change this value.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: BTreeMap<String, Arc<TensorVal>>,
        optimizer: Option<&AdamW>,
        schedule: Option<&CosineSchedule>,
        rng: Option<&GeneratorVal>,
        step: i64,
        epoch: i64,
        seed: i64,
        meta: BTreeMap<String, String>,
        adapter_config: Option<Json>,
    ) -> Self {
        let opt = optimizer.map(|o| OptimizerSnapshot {
            kind: "AdamW".into(),
            beta1: o.beta1,
            beta2: o.beta2,
            eps: o.eps,
            weight_decay: o.weight_decay,
            loss_scale: o.loss_scale,
            master_weights: o.master_weights,
            base_lr: o.lr,
            step: o.step,
            slots: o
                .flat_state()
                .into_iter()
                .map(|(k, v)| (k, Arc::new(v)))
                .collect(),
        });
        Self {
            dtype: dominant_dtype(&params),
            params,
            optimizer: opt,
            schedule: schedule.cloned(),
            rng: rng.map(|g| g.state()),
            step,
            epoch,
            seed,
            meta,
            adapter_config,
        }
    }

    pub fn to_adamw(&self) -> Result<AdamW, String> {
        let o = self.optimizer.as_ref().ok_or_else(|| {
            format!("{CKPT}.State::optimizer: state has no optimizer (saved with optimizer = None)")
        })?;
        let flat: std::collections::BTreeMap<String, TensorVal> = o
            .slots
            .iter()
            .map(|(k, v)| (k.clone(), (**v).clone()))
            .collect();
        AdamW::from_flat_state(
            o.base_lr,
            o.beta1,
            o.beta2,
            o.eps,
            o.weight_decay,
            o.loss_scale,
            o.master_weights,
            o.step,
            &flat,
        )
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn json_obj(entries: impl IntoIterator<Item = (String, Json)>) -> Json {
    let mut m = JsonMap::new();
    for (k, v) in entries {
        m.insert(k, v);
    }
    Json::Object(m)
}

fn write_shards(
    dir: &Path,
    prefix: &str,
    tensors: &BTreeMap<String, Arc<TensorVal>>,
    fp32_only: bool,
) -> Result<Vec<Json>, String> {
    let mut groups: Vec<BTreeMap<String, Arc<TensorVal>>> = vec![BTreeMap::new()];
    let mut sizes = vec![0usize];
    for (name, t) in tensors {
        if fp32_only && dtype_name(t) != "F32" {
            return Err(format!(
                "{CKPT}.save: optimizer tensor `{name}` must be FP32, found {}",
                dtype_name(t)
            ));
        }
        let sz = tensor_bytes(t) + 8 + name.len() + 64;
        let last = groups.len() - 1;
        if sizes[last] > 0 && sizes[last] + sz > MAX_SHARD_BYTES {
            groups.push(BTreeMap::new());
            sizes.push(0);
        }
        let last = groups.len() - 1;
        groups[last].insert(name.clone(), Arc::clone(t));
        sizes[last] += sz;
    }
    let total = groups.len().max(1);
    let mut manifests = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        let file = format!("{prefix}-{:05}-of-{:05}.safetensors", i + 1, total);
        let path = dir.join(&file);
        safetensors_hf::write_safetensors(&path, group)?;
        let bytes = fs::read(&path)
            .map_err(|e| format!("{CKPT}.save: cannot read {file} for checksum: {e}"))?;
        manifests.push(json_obj([
            ("file".into(), Json::String(file)),
            (
                "tensors".into(),
                Json::Array(group.keys().map(|k| Json::String(k.clone())).collect()),
            ),
            ("byte_size".into(), Json::from(bytes.len())),
            ("sha256".into(), Json::String(sha256_hex(&bytes))),
        ]));
    }
    Ok(manifests)
}

fn write_json_fsynced(path: &Path, text: &str) -> Result<(), String> {
    let mut f = File::create(path)
        .map_err(|e| format!("{CKPT}.save: cannot create `{}`: {e}", path.display()))?;
    f.write_all(text.as_bytes())
        .map_err(|e| format!("{CKPT}.save: cannot write `{}`: {e}", path.display()))?;
    f.sync_all()
        .map_err(|e| format!("{CKPT}.save: cannot fsync `{}`: {e}", path.display()))?;
    Ok(())
}

/// `std.checkpoint.save(dir, state, force?)`.
pub fn save(dir: &str, state: &State, force: bool) -> Result<(), String> {
    let target = Path::new(dir);
    let manifest_path = target.join("checkpoint.json");
    if manifest_path.exists() {
        let old: Json = serde_json::from_str(&fs::read_to_string(&manifest_path).map_err(|e| {
            format!(
                "{CKPT}.save: cannot read `{}`: {e}",
                manifest_path.display()
            )
        })?)
        .map_err(|e| format!("{CKPT}.save: invalid checkpoint.json: {e}"))?;
        let old_step = old.get("step").and_then(Json::as_i64).unwrap_or(0);
        if old_step > state.step && !force {
            return Err(format!(
                "{CKPT}.save: refusing to overwrite checkpoint at step {old_step} with older step {}; pass force = true",
                state.step
            ));
        }
    }
    let tmp = format!("{dir}.tmp-{}", std::process::id());
    let tmp_path = Path::new(&tmp);
    if tmp_path.exists() {
        fs::remove_dir_all(tmp_path)
            .map_err(|e| format!("{CKPT}.save: cannot clean `{tmp}`: {e}"))?;
    }
    let result = (|| -> Result<(), String> {
        fs::create_dir_all(tmp_path)
            .map_err(|e| format!("{CKPT}.save: cannot create `{tmp}`: {e}"))?;
        let param_shards = write_shards(tmp_path, "params", &state.params, false)?;
        let opt_shards = match &state.optimizer {
            Some(o) => write_shards(tmp_path, "opt", &o.slots, true)?,
            None => Vec::new(),
        };
        // Write PEFT adapter files when the state contains LoRA tensors.
        let adapters: BTreeMap<String, Arc<TensorVal>> = state
            .params
            .iter()
            .filter(|(k, _)| k.starts_with("base_model.model."))
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();
        if !adapters.is_empty() {
            safetensors_hf::write_safetensors(
                &tmp_path.join("adapter_model.safetensors"),
                &adapters,
            )?;
            let cfg = state.adapter_config.clone().unwrap_or_else(|| {
                let rank = adapters
                    .keys()
                    .find(|k| k.ends_with(".lora_A.weight"))
                    .and_then(|k| adapters[k].shape.first().copied())
                    .unwrap_or(16);
                let targets: Vec<Json> = adapters
                    .keys()
                    .filter_map(|k| {
                        k.strip_prefix("base_model.model.")
                            .and_then(|k| k.split_once(".lora_").map(|(a, _)| a))
                            .and_then(|a| a.rsplit('.').next())
                            .map(|name| name.to_string())
                    })
                    .collect::<std::collections::BTreeSet<String>>()
                    .into_iter()
                    .map(Json::String)
                    .collect();
                json_obj([
                    (
                        "base_model_name_or_path".into(),
                        Json::String(String::new()),
                    ),
                    ("bias".into(), Json::String("none".into())),
                    ("r".into(), Json::from(rank)),
                    ("target_modules".into(), Json::Array(targets)),
                    ("task_type".into(), Json::String("CAUSAL_LM".into())),
                ])
            });
            write_json_fsynced(
                &tmp_path.join("adapter_config.json"),
                &serde_json::to_string_pretty(&cfg).map_err(|e| format!("{CKPT}.save: {e}"))?,
            )?;
        }
        let mut manifest: BTreeMap<String, Json> = BTreeMap::new();
        manifest.insert("format".into(), Json::String(FORMAT.into()));
        manifest.insert("version".into(), Json::from(VERSION));
        manifest.insert(
            "telvax_version".into(),
            Json::String(env!("CARGO_PKG_VERSION").into()),
        );
        manifest.insert(
            "created_at".into(),
            Json::String(chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()),
        );
        manifest.insert("step".into(), Json::from(state.step));
        manifest.insert("epoch".into(), Json::from(state.epoch));
        manifest.insert("seed".into(), Json::from(state.seed));
        match state.rng {
            Some(s) => {
                manifest.insert(
                    "rng".into(),
                    json_obj([
                        ("algorithm".into(), Json::String("xoshiro256**".into())),
                        (
                            "state".into(),
                            Json::Array(s.iter().map(|v| Json::from(*v)).collect()),
                        ),
                    ]),
                );
            }
            None => {
                manifest.insert("rng".into(), Json::Null);
            }
        }
        manifest.insert("dtype".into(), Json::String(state.dtype.clone()));
        manifest.insert("shards".into(), Json::Array(param_shards));
        if let Some(o) = &state.optimizer {
            manifest.insert(
                "optimizer".into(),
                json_obj([
                    ("kind".into(), Json::String(o.kind.clone())),
                    ("beta1".into(), Json::from(o.beta1)),
                    ("beta2".into(), Json::from(o.beta2)),
                    ("eps".into(), Json::from(o.eps)),
                    ("weight_decay".into(), Json::from(o.weight_decay)),
                    ("loss_scale".into(), Json::from(o.loss_scale)),
                    ("master_weights".into(), Json::Bool(o.master_weights)),
                    ("base_lr".into(), Json::from(o.base_lr)),
                    ("step".into(), Json::from(o.step)),
                    ("shards".into(), Json::Array(opt_shards)),
                ]),
            );
        }
        if let Some(s) = &state.schedule {
            manifest.insert(
                "scheduler".into(),
                json_obj([
                    ("kind".into(), Json::String("CosineSchedule".into())),
                    ("total_steps".into(), Json::from(s.total_steps)),
                    ("min_lr".into(), Json::from(s.min_lr)),
                    ("warmup_steps".into(), Json::from(s.warmup_steps)),
                    ("base_lr".into(), Json::from(s.base_lr)),
                    ("step".into(), Json::from(s.step)),
                ]),
            );
        }
        manifest.insert(
            "meta".into(),
            Json::Object(
                state
                    .meta
                    .iter()
                    .map(|(k, v)| (k.clone(), Json::String(v.clone())))
                    .collect(),
            ),
        );
        write_json_fsynced(
            &tmp_path.join("checkpoint.json"),
            &serde_json::to_string_pretty(&Json::Object(manifest.into_iter().collect()))
                .map_err(|e| format!("{CKPT}.save: {e}"))?,
        )?;
        // fsync the directory itself.
        if let Ok(d) = File::open(tmp_path) {
            let _ = d.sync_all();
        }
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_dir_all(tmp_path);
        return Err(e);
    }
    if target.exists() {
        if force {
            fs::remove_dir_all(target)
                .map_err(|e| format!("{CKPT}.save: cannot replace `{dir}`: {e}"))?;
        } else {
            let _ = fs::remove_dir_all(tmp_path);
            return Err(format!(
                "{CKPT}.save: checkpoint already exists at `{dir}`; pass force = true"
            ));
        }
    }
    fs::rename(tmp_path, target)
        .map_err(|e| format!("{CKPT}.save: cannot rename `{tmp}` to `{dir}`: {e}"))?;
    Ok(())
}

fn read_shards(
    dir: &Path,
    list: &Json,
    what: &str,
) -> Result<BTreeMap<String, Arc<TensorVal>>, String> {
    let mut out: BTreeMap<String, Arc<TensorVal>> = BTreeMap::new();
    let Some(shards) = list.as_array() else {
        return Err(format!("{CKPT}.load: `{what}.shards` must be an array"));
    };
    for shard in shards {
        let file = shard
            .get("file")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("{CKPT}.load: shard has no `file`"))?;
        let expected_sha = shard
            .get("sha256")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("{CKPT}.load: shard `{file}` has no `sha256`"))?;
        let expected_size = shard
            .get("byte_size")
            .and_then(Json::as_u64)
            .ok_or_else(|| format!("{CKPT}.load: shard `{file}` has no `byte_size`"))?;
        let listed: Vec<String> = shard
            .get("tensors")
            .and_then(Json::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Json::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let path = dir.join(file);
        let bytes = fs::read(&path)
            .map_err(|e| format!("{CKPT}.load: cannot read `{}`: {e}", path.display()))?;
        let got = sha256_hex(&bytes);
        if got != expected_sha {
            return Err(format!(
                "{CKPT}.load: checksum mismatch for `{file}`: expected {expected_sha}, got {got}"
            ));
        }
        if bytes.len() as u64 != expected_size {
            return Err(format!(
                "{CKPT}.load: byte_size mismatch for `{file}`: expected {expected_size}, got {}",
                bytes.len()
            ));
        }
        let tensors = safetensors_hf::load_safetensors(&path.to_string_lossy())?;
        if tensors.len() != listed.len() || listed.iter().any(|k| !tensors.contains_key(k)) {
            return Err(format!("{CKPT}.load: tensor list mismatch for `{file}`"));
        }
        for (k, v) in tensors {
            if out.insert(k.clone(), v).is_some() {
                return Err(format!("{CKPT}.load: duplicate tensor key `{k}`"));
            }
        }
    }
    Ok(out)
}

/// `std.checkpoint.load(dir) -> State`.
#[allow(clippy::collapsible_if)]
pub fn load(dir: &str) -> Result<State, String> {
    let path = Path::new(dir).join("checkpoint.json");
    let text = fs::read_to_string(&path)
        .map_err(|_| format!("{CKPT}.load: checkpoint.json not found in `{dir}`"))?;
    let manifest: Json = serde_json::from_str(&text)
        .map_err(|e| format!("{CKPT}.load: invalid checkpoint.json: {e}"))?;
    if manifest.get("format").and_then(Json::as_str) != Some(FORMAT) {
        return Err(format!(
            "{CKPT}.load: invalid format in checkpoint.json; expected `{FORMAT}`"
        ));
    }
    let version = manifest.get("version").and_then(Json::as_u64).unwrap_or(0);
    if version != VERSION {
        return Err(format!(
            "{CKPT}.save: unsupported format version {version}; this runtime supports version {VERSION}"
        ));
    }
    let params = read_shards(Path::new(dir), &manifest["shards"], "shards")?;
    let rng = match manifest.get("rng") {
        None | Some(Json::Null) => None,
        Some(r) => {
            let algo = r.get("algorithm").and_then(Json::as_str).unwrap_or("");
            if algo != "xoshiro256**" {
                return Err(format!(
                    "{CKPT}.load: RNG algorithm `{algo}` is unsupported; expected `xoshiro256**`"
                ));
            }
            let arr = r.get("state").and_then(Json::as_array).ok_or_else(|| {
                format!("{CKPT}.load: RNG state must be an array of 4 u64 values")
            })?;
            if arr.len() != 4 {
                return Err(format!("{CKPT}.load: RNG state must have 4 u64 values"));
            }
            let mut s = [0u64; 4];
            for (i, v) in arr.iter().enumerate() {
                s[i] = v
                    .as_u64()
                    .ok_or_else(|| format!("{CKPT}.load: RNG state entry {i} is not a u64"))?;
            }
            Some(s)
        }
    };
    let optimizer = match manifest.get("optimizer") {
        None | Some(Json::Null) => None,
        Some(o) => {
            let slots = read_shards(Path::new(dir), &o["shards"], "optimizer")?;
            let params_set: HashSet<&String> = params.keys().collect();
            let master = o
                .get("master_weights")
                .and_then(Json::as_bool)
                .unwrap_or(true);
            for p in &params_set {
                let prefixes: &[&str] = if master {
                    &["m", "v", "master"]
                } else {
                    &["m", "v"]
                };
                for prefix in prefixes {
                    let key = format!("{prefix}:{p}");
                    if !slots.contains_key(&key) {
                        return Err(format!(
                            "{CKPT}.load: `optimizer.slots` is missing `{key}` required by parameter `{p}`"
                        ));
                    }
                }
            }
            for k in slots.keys() {
                if k != "step" && !k.contains(':') {
                    return Err(format!("{CKPT}.load: unexpected optimizer slot `{k}`"));
                }
                if let Some(p) = k.split_once(':').map(|(_, p)| p) {
                    if !params_set.contains(&p.to_string()) {
                        return Err(format!(
                            "{CKPT}.load: optimizer slot `{k}` has no parameter `{p}`"
                        ));
                    }
                }
            }
            Some(OptimizerSnapshot {
                kind: o
                    .get("kind")
                    .and_then(Json::as_str)
                    .unwrap_or("AdamW")
                    .into(),
                beta1: o.get("beta1").and_then(Json::as_f64).unwrap_or(0.9),
                beta2: o.get("beta2").and_then(Json::as_f64).unwrap_or(0.95),
                eps: o.get("eps").and_then(Json::as_f64).unwrap_or(1e-8),
                weight_decay: o.get("weight_decay").and_then(Json::as_f64).unwrap_or(0.0),
                loss_scale: o.get("loss_scale").and_then(Json::as_f64).unwrap_or(1.0),
                master_weights: master,
                base_lr: o.get("base_lr").and_then(Json::as_f64).unwrap_or(2e-4),
                step: o.get("step").and_then(Json::as_u64).unwrap_or(0),
                slots,
            })
        }
    };
    let schedule = match manifest.get("scheduler") {
        None | Some(Json::Null) => None,
        Some(s) => {
            let base_lr = s.get("base_lr").and_then(Json::as_f64).unwrap_or(2e-4);
            if let Some(o) = &optimizer
                && (base_lr - o.base_lr).abs() > 1e-12
            {
                return Err(format!(
                    "{CKPT}.load: scheduler base_lr {base_lr} differs from optimizer base_lr {}",
                    o.base_lr
                ));
            }
            Some(CosineSchedule {
                total_steps: s.get("total_steps").and_then(Json::as_u64).unwrap_or(1) as usize,
                min_lr: s.get("min_lr").and_then(Json::as_f64).unwrap_or(0.0),
                warmup_steps: s.get("warmup_steps").and_then(Json::as_u64).unwrap_or(0) as usize,
                base_lr,
                step: s.get("step").and_then(Json::as_u64).unwrap_or(0) as usize,
            })
        }
    };
    let meta: BTreeMap<String, String> = manifest
        .get("meta")
        .and_then(Json::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
                .collect()
        })
        .unwrap_or_default();
    let adapter_config = if Path::new(dir).join("adapter_config.json").exists() {
        let txt = fs::read_to_string(Path::new(dir).join("adapter_config.json"))
            .map_err(|e| format!("{CKPT}.load: cannot read adapter_config.json: {e}"))?;
        serde_json::from_str(&txt).ok()
    } else {
        None
    };
    Ok(State {
        params,
        optimizer,
        schedule,
        rng,
        step: manifest.get("step").and_then(Json::as_i64).unwrap_or(0),
        epoch: manifest.get("epoch").and_then(Json::as_i64).unwrap_or(0),
        seed: manifest.get("seed").and_then(Json::as_i64).unwrap_or(0),
        meta,
        dtype: manifest
            .get("dtype")
            .and_then(Json::as_str)
            .unwrap_or("f32")
            .to_string(),
        adapter_config,
    })
}

pub(crate) fn want_state(v: &Value) -> Result<Arc<State>, RuntimeError> {
    match v {
        Value::Native(Native::CheckpointState(s)) => Ok(Arc::clone(s)),
        _ => err(format!("{CKPT}: expected State, found {}", v.type_name())),
    }
}

fn opt_arg(v: Option<&Value>) -> Result<bool, RuntimeError> {
    match v {
        None => Ok(false),
        Some(Value::Enum(e)) if e.variant == "None" => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => err(format!(
            "{CKPT}.save: force must be a Bool, found {}",
            other.type_name()
        )),
    }
}

fn native_opt(v: &Value) -> Result<Option<AdamW>, RuntimeError> {
    match v {
        Value::Native(Native::Opt(o)) => {
            Ok(Some(o.read().unwrap_or_else(|e| e.into_inner()).clone()))
        }
        Value::Native(Native::OptV2(o)) => Ok(Some(o.to_adamw()?)),
        _ => err(format!("{CKPT}.State::new: optimizer must be AdamW")),
    }
}

fn want_opt(v: Option<&Value>) -> Result<Option<AdamW>, RuntimeError> {
    match v {
        None => Ok(None),
        Some(Value::Enum(e)) if e.variant == "None" => Ok(None),
        Some(Value::Enum(e)) => native_opt(e.fields.first().unwrap_or(&Value::Unit)),
        Some(other) => native_opt(other).map_err(|_| {
            RuntimeError::new(format!(
                "{CKPT}.State::new: optimizer must be an Optimizer, found {}",
                other.type_name()
            ))
        }),
    }
}

fn native_sched(v: &Value) -> Result<Option<CosineSchedule>, RuntimeError> {
    match v {
        Value::Native(Native::Schedule(s)) => {
            Ok(Some(s.read().unwrap_or_else(|e| e.into_inner()).clone()))
        }
        Value::Native(Native::ScheduleV2(s)) => Ok(s.to_cosine()),
        _ => err(format!("{CKPT}.State::new: schedule must be a Schedule")),
    }
}

fn want_sched(v: Option<&Value>) -> Result<Option<CosineSchedule>, RuntimeError> {
    match v {
        None => Ok(None),
        Some(Value::Enum(e)) if e.variant == "None" => Ok(None),
        Some(Value::Enum(e)) => native_sched(e.fields.first().unwrap_or(&Value::Unit)),
        Some(other) => native_sched(other).map_err(|_| {
            RuntimeError::new(format!(
                "{CKPT}.State::new: schedule must be a Schedule, found {}",
                other.type_name()
            ))
        }),
    }
}

fn want_rng(v: Option<&Value>) -> Result<Option<Arc<GeneratorVal>>, RuntimeError> {
    match v {
        None => Ok(None),
        Some(Value::Enum(e)) if e.variant == "None" => Ok(None),
        Some(Value::Enum(e)) => match e.fields.first() {
            Some(Value::Native(Native::Generator(g))) => Ok(Some(Arc::clone(g))),
            _ => err(format!("{CKPT}.State::new: rng must be a Generator")),
        },
        Some(Value::Native(Native::Generator(g))) => Ok(Some(Arc::clone(g))),
        Some(other) => err(format!(
            "{CKPT}.State::new: rng must be a Generator, found {}",
            other.type_name()
        )),
    }
}

fn want_int_arg(v: Option<&Value>, default: i64, i: usize) -> Result<i64, RuntimeError> {
    match v {
        None => Ok(default),
        Some(Value::Int(x)) => Ok(*x),
        _ => err(format!("{CKPT}.State::new: argument {i} must be an Int")),
    }
}

fn want_tensor_map(args: &[Value]) -> Result<BTreeMap<String, Arc<TensorVal>>, RuntimeError> {
    let Value::Map(m) = &args[0] else {
        return err(format!(
            "{CKPT}.State::new: params must be a Map[Text, Tensor]"
        ));
    };
    let mut out = BTreeMap::new();
    for (k, v) in m.entries() {
        let MapKey::Str(name) = k else {
            return err(format!("{CKPT}.State::new: parameter keys must be Text"));
        };
        let Value::Tensor(t) = v else {
            return err(format!(
                "{CKPT}.State::new: parameter `{name}` must be a Tensor"
            ));
        };
        out.insert(name.to_string(), t);
    }
    Ok(out)
}

fn want_meta(args: &[Value]) -> Result<BTreeMap<String, String>, RuntimeError> {
    let mut out = BTreeMap::new();
    match args.get(7) {
        None => {}
        Some(Value::Enum(e)) if e.variant == "None" => {}
        Some(Value::Map(m)) => {
            for (k, v) in m.entries() {
                let MapKey::Str(key) = k else {
                    return err(format!("{CKPT}.State::new: meta keys must be Text"));
                };
                let Value::Str(s) = v else {
                    return err(format!("{CKPT}.State::new: meta values must be Text"));
                };
                out.insert(key.to_string(), s.to_string());
            }
        }
        Some(other) => {
            return err(format!(
                "{CKPT}.State::new: meta must be a Map, found {}",
                other.type_name()
            ));
        }
    }
    Ok(out)
}

pub(crate) fn state_new(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(1..=8).contains(&args.len()) {
        return err(format!(
            "{CKPT}.State::new: expected 1 to 8 arguments, found {}",
            args.len()
        ));
    }
    let params = want_tensor_map(args)?;
    let opt = want_opt(args.get(1))?;
    let sched = want_sched(args.get(2))?;
    let rng = want_rng(args.get(3))?;
    let step = want_int_arg(args.get(4), 0, 5)?;
    let epoch = want_int_arg(args.get(5), 0, 6)?;
    let seed = want_int_arg(args.get(6), 0, 7)?;
    let meta = want_meta(args)?;
    let state = State::new(
        params,
        opt.as_ref(),
        sched.as_ref(),
        rng.as_deref(),
        step,
        epoch,
        seed,
        meta,
        None,
    );
    Ok(Value::Native(Native::CheckpointState(Arc::new(state))))
}

pub(crate) fn save_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(2..=3).contains(&args.len()) {
        return err(format!("{CKPT}.save: expected 2 to 3 arguments"));
    }
    let Value::Str(dir) = &args[0] else {
        return err(format!("{CKPT}.save: dir must be Text"));
    };
    let state = want_state(&args[1])?;
    let force = opt_arg(args.get(2))?;
    save(dir, &state, force)
        .map(|_| Value::Unit)
        .map_err(RuntimeError::new)
}

pub(crate) fn load_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 1 {
        return err(format!("{CKPT}.load: expected 1 argument"));
    }
    let Value::Str(dir) = &args[0] else {
        return err(format!("{CKPT}.load: dir must be Text"));
    };
    load(dir)
        .map(|s| Value::Native(Native::CheckpointState(Arc::new(s))))
        .map_err(RuntimeError::new)
}

pub(crate) fn method(s: &Arc<State>, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("State.{name} takes no arguments"));
    }
    match name {
        "step" => Ok(Value::Int(s.step)),
        "epoch" => Ok(Value::Int(s.epoch)),
        "seed" => Ok(Value::Int(s.seed)),
        "params" => Ok(safetensors_hf::tensor_map_value(&s.params)),
        "meta" => Ok(Value::map(
            s.meta
                .iter()
                .map(|(k, v)| (MapKey::Str(k.as_str().into()), Value::str(v.as_str())))
                .collect::<Vec<_>>(),
        )),
        "optimizer" => match &s.optimizer {
            None => err(format!(
                "{CKPT}.State::optimizer: state has no optimizer (saved with optimizer = None)"
            )),
            Some(_) => s
                .to_adamw()
                .map(|o| Value::Native(Native::Opt(Arc::new(std::sync::RwLock::new(o)))))
                .map_err(RuntimeError::new),
        },
        "schedule" => match &s.schedule {
            None => err(format!("{CKPT}.State::schedule: state has no schedule")),
            Some(sc) => Ok(Value::Native(Native::Schedule(Arc::new(
                std::sync::RwLock::new(sc.clone()),
            )))),
        },
        "rng" => match s.rng {
            None => err(format!("{CKPT}.State::rng: state has no RNG")),
            Some(st) => Ok(Value::Native(Native::Generator(Arc::new(
                GeneratorVal::from_state(st),
            )))),
        },
        other => err(format!("State has no method `{other}`")),
    }
}

/// SHA-256 of a file, as lowercase hex (used by `telvax eval` and benchmark manifests).
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("{CKPT}: cannot read `{}`: {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}
