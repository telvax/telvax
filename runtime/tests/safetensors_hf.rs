//! RFC 0052 / #626: Hugging Face safetensors, sharded indexes and `Config::from_file`.

use std::sync::Arc;

use telvax_runtime::{Interp, MapKey, Value};

fn load(program: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(program);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).unwrap()
}

const API: &str = r#"
from std.transformer import Config
from std.json import Value
fn load_st(path: Text) -> Result[Map[Text, Tensor], Text]:
    std.model.load_safetensors(path)

fn load_sh(dir: Text) -> Result[Map[Text, Tensor], Text]:
    std.model.load_sharded(dir)

fn config(path: Text) -> Result[Config, Text]:
    std.transformer.Config.from_file(path)

fn arch(c: Config) -> List[Text]:
    c.architectures()

fn hidden(c: Config) -> Int:
    c.hidden_size()

fn layers(c: Config) -> Int:
    c.num_hidden_layers()

fn heads(c: Config) -> Int:
    c.num_attention_heads()

fn kv_heads(c: Config) -> Int:
    c.num_key_value_heads()

fn inter(c: Config) -> Int:
    c.intermediate_size()

fn head_dim(c: Config) -> Int:
    c.head_dim()

fn theta(c: Config) -> Float:
    c.rope_theta()

fn eps(c: Config) -> Float:
    c.rms_norm_eps()

fn vocab(c: Config) -> Int:
    c.vocab_size()

fn maxpos(c: Config) -> Int?:
    c.max_position_embeddings()

fn tied(c: Config) -> Bool:
    c.tie_word_embeddings()

fn eos(c: Config) -> Int?:
    c.eos_token_id()

fn rope(c: Config) -> Value:
    c.rope_scaling()
"#;

fn entry(
    name: &str,
    dtype: &str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
) -> (String, String, Vec<usize>, Vec<u8>) {
    (name.to_string(), dtype.to_string(), shape, bytes)
}

/// Build a valid safetensors file from `(name, dtype, shape, bytes)` entries, plus optional metadata.
fn write_safetensors(
    path: &std::path::Path,
    entries: &[(String, String, Vec<usize>, Vec<u8>)],
    metadata: Option<serde_json::Value>,
) {
    let mut header = serde_json::Map::new();
    if let Some(m) = metadata {
        header.insert("__metadata__".into(), m);
    }
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let begin = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [begin, data.len()],
            }),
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

fn write_raw(path: &std::path::Path, header: &str, data: &[u8]) {
    let mut head = header.as_bytes().to_vec();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    out.extend_from_slice(data);
    std::fs::write(path, out).unwrap();
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "telvax-hf-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ok_map(v: Value) -> Arc<telvax_runtime::MapVal> {
    match v {
        Value::Ok(inner) => match *inner {
            Value::Map(m) => m,
            other => panic!("expected Map, got {other:?}"),
        },
        other => panic!("expected Ok, got {other:?}"),
    }
}

fn expect_eq(got: Value, want: Value) {
    assert_eq!(format!("{got}"), format!("{want}"));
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

fn tensor_of(m: &Arc<telvax_runtime::MapVal>, key: &str) -> Arc<telvax_runtime::TensorVal> {
    match m.get(&MapKey::Str(Arc::from(key))).unwrap() {
        Value::Tensor(t) => t,
        other => panic!("tensor `{key}` is {other:?}"),
    }
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn load_safetensors_all_dtypes_metadata_and_aliases() {
    let dir = temp_dir("dtypes");
    let path = dir.join("model.safetensors");
    let entries = vec![
        entry("f32", "F32", vec![2, 2], f32_bytes(&[1.0, -2.5, 3.25, 0.0])),
        entry("f16", "F16", vec![2], vec![0x00, 0x3c, 0x00, 0xbc]), // 1.0, -1.0
        entry("bf16", "BF16", vec![2], vec![0x80, 0x3f, 0x80, 0xbf]), // 1.0, -1.0
        entry("f64", "F64", vec![1], 1.5f64.to_le_bytes().to_vec()),
        entry(
            "i64",
            "I64",
            vec![2],
            (-7i64)
                .to_le_bytes()
                .iter()
                .chain(&42i64.to_le_bytes())
                .copied()
                .collect(),
        ),
        entry("i32", "I32", vec![1], 17i32.to_le_bytes().to_vec()),
        entry("bool", "BOOL", vec![3], vec![1, 0, 1]),
    ];
    write_safetensors(
        &path,
        &entries,
        Some(serde_json::json!({"format": "pt", "metadata": {"anything": true}})),
    );
    let i = load(API);
    let m = ok_map(
        i.call("load_st", vec![Value::str(path.to_str().unwrap())])
            .unwrap(),
    );
    assert_eq!(m.len(), 7);
    assert_eq!(
        tensor_of(&m, "f32").to_f32_vec(),
        vec![1.0, -2.5, 3.25, 0.0]
    );
    assert_eq!(tensor_of(&m, "f32").shape, vec![2, 2]);
    assert_eq!(tensor_of(&m, "f16").to_f32_vec(), vec![1.0, -1.0]);
    assert_eq!(tensor_of(&m, "bf16").to_f32_vec(), vec![1.0, -1.0]);
    assert_eq!(tensor_of(&m, "f64").to_f64_vec(), vec![1.5]);
    assert_eq!(tensor_of(&m, "i64").to_f64_vec(), vec![-7.0, 42.0]);
    assert_eq!(tensor_of(&m, "i32").to_f64_vec(), vec![17.0]);
    assert_eq!(tensor_of(&m, "bool").to_f64_vec(), vec![1.0, 0.0, 1.0]);

    // Shared storage alias (identical data_offsets) and `__location__` alias entry.
    let alias_path = dir.join("aliases.safetensors");
    write_raw(
        &alias_path,
        r#"{"embed": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
             "head_shared": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
             "head_alias": {"__location__": "embed", "__dtype__": "F32", "__shape__": [2]}}"#,
        &f32_bytes(&[4.0, 5.0]),
    );
    let m = ok_map(
        i.call("load_st", vec![Value::str(alias_path.to_str().unwrap())])
            .unwrap(),
    );
    assert_eq!(m.len(), 3);
    assert!(Arc::ptr_eq(
        &tensor_of(&m, "embed"),
        &tensor_of(&m, "head_shared")
    ));
    assert!(Arc::ptr_eq(
        &tensor_of(&m, "embed"),
        &tensor_of(&m, "head_alias")
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_safetensors_named_errors() {
    let dir = temp_dir("errors");
    let i = load(API);
    let call = |p: &std::path::Path| {
        err_text(
            i.call("load_st", vec![Value::str(p.to_str().unwrap())])
                .unwrap(),
        )
    };

    let p = dir.join("big.safetensors");
    std::fs::write(&p, 999_999_999u64.to_le_bytes()).unwrap();
    assert!(call(&p).contains("header length 999999999 exceeds limit 104857600"));

    let p = dir.join("json.safetensors");
    write_raw(&p, "{not json", &[]);
    assert!(call(&p).contains("invalid JSON header:"));

    let p = dir.join("dtype.safetensors");
    write_raw(
        &p,
        r#"{"w": {"dtype": "F8_E4M3FN", "shape": [2], "data_offsets": [0, 2]}}"#,
        &[0, 0],
    );
    let e = call(&p);
    assert!(
        e.contains("unsupported dtype `F8_E4M3FN` for tensor `w`"),
        "{e}"
    );
    assert!(e.contains("supported: F32, F16, BF16, F64, I64, I32, BOOL"));

    let p = dir.join("offset.safetensors");
    write_raw(
        &p,
        r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [10, 20]}}"#,
        &[0u8; 16],
    );
    assert!(call(&p).contains("tensor `w` data offsets [10, 20] exceed file length 16"));

    let p = dir.join("shape.safetensors");
    write_raw(
        &p,
        r#"{"w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 16]}}"#,
        &[0u8; 16],
    );
    assert!(call(&p).contains("tensor `w` shape [2, 3] does not match data byte length 16"));

    let p = dir.join("overlap.safetensors");
    write_raw(
        &p,
        r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
             "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}"#,
        &[0u8; 16],
    );
    assert!(call(&p).contains("overlap"));

    let p = dir.join("dup.safetensors");
    write_raw(
        &p,
        r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
             "a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}"#,
        &[0u8; 8],
    );
    assert!(call(&p).contains("duplicate key `a`"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_sharded_index_aliases_and_errors() {
    let dir = temp_dir("sharded");
    let s1 = vec![entry(
        "model.embed_tokens.weight",
        "F32",
        vec![4, 2],
        f32_bytes(&[1.0; 8]),
    )];
    let s2 = vec![entry(
        "model.norm.weight",
        "F32",
        vec![2],
        f32_bytes(&[2.0, 3.0]),
    )];
    write_safetensors(&dir.join("model-00001-of-00002.safetensors"), &s1, None);
    write_safetensors(&dir.join("model-00002-of-00002.safetensors"), &s2, None);
    // 8 + 2 floats = 10 tensors of 4 bytes -> 40 bytes total, including the alias.
    let index = serde_json::json!({
        "metadata": {"total_size": 72},
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "lm_head.weight": {
                "__location__": "model-00001-of-00002.safetensors",
                "__dtype__": "F32",
                "__shape__": [4, 2]
            },
            "model.norm.weight": "model-00002-of-00002.safetensors"
        }
    });
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    let i = load(API);
    let m = ok_map(
        i.call("load_sh", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    assert_eq!(m.len(), 3);
    assert!(Arc::ptr_eq(
        &tensor_of(&m, "model.embed_tokens.weight"),
        &tensor_of(&m, "lm_head.weight")
    ));
    assert_eq!(
        tensor_of(&m, "model.norm.weight").to_f32_vec(),
        vec![2.0, 3.0]
    );

    // Missing shard.
    let e = err_text(
        i.call(
            "load_sh",
            vec![Value::str(dir.join("missing").to_str().unwrap())],
        )
        .unwrap(),
    );
    assert!(e.contains("cannot read"), "{e}");
    let mut bad = index.clone();
    bad["weight_map"]["model.norm.weight"] = serde_json::json!("model-00003-of-00003.safetensors");
    std::fs::write(dir.join("model.safetensors.index.json"), bad.to_string()).unwrap();
    let e = err_text(
        i.call("load_sh", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    assert!(
        e.contains("weight_map entry `model.norm.weight` points to missing shard `model-00003-of-00003.safetensors`"),
        "{e}"
    );

    // Path traversal.
    let mut bad = index.clone();
    bad["weight_map"]["model.norm.weight"] = serde_json::json!("../outside.safetensors");
    std::fs::write(dir.join("model.safetensors.index.json"), bad.to_string()).unwrap();
    let e = err_text(
        i.call("load_sh", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    assert!(
        e.contains("path `../outside.safetensors` is not inside the model directory"),
        "{e}"
    );

    // total_size mismatch.
    let mut bad = index.clone();
    bad["metadata"]["total_size"] = serde_json::json!(1000);
    std::fs::write(dir.join("model.safetensors.index.json"), bad.to_string()).unwrap();
    let e = err_text(
        i.call("load_sh", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    assert!(
        e.contains("total_size 1000 does not match loaded tensors 72"),
        "{e}"
    );

    // Duplicate weight_map key in raw JSON.
    let raw = r#"{"metadata":{"total_size":72},"weight_map":{
        "a":"model-00001-of-00002.safetensors",
        "a":"model-00002-of-00002.safetensors"}}"#;
    std::fs::write(dir.join("model.safetensors.index.json"), raw).unwrap();
    let e = err_text(
        i.call("load_sh", vec![Value::str(dir.to_str().unwrap())])
            .unwrap(),
    );
    assert!(e.contains("duplicate key `a` in weight_map"), "{e}");

    std::fs::remove_dir_all(&dir).unwrap();
}

fn tiny_config(arch: &str) -> serde_json::Value {
    serde_json::json!({
        "architectures": [arch],
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "vocab_size": 64,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "tie_word_embeddings": true,
        "eos_token_id": 2,
        "rope_scaling": {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}
    })
}

#[test]
fn config_from_file_parses_and_validates() {
    let dir = temp_dir("config");
    let path = dir.join("config.json");
    std::fs::write(&path, tiny_config("Qwen2ForCausalLM").to_string()).unwrap();
    let i = load(API);
    let arg = Value::str(path.to_str().unwrap());
    let c = match i.call("config", vec![arg.clone()]).unwrap() {
        Value::Ok(c) => *c,
        other => panic!("expected Ok(Config), got {other:?}"),
    };
    expect_eq(
        i.call("arch", vec![c.clone()]).unwrap(),
        Value::vec(vec![Value::str("Qwen2ForCausalLM")]),
    );
    expect_eq(i.call("hidden", vec![c.clone()]).unwrap(), Value::Int(32));
    expect_eq(i.call("layers", vec![c.clone()]).unwrap(), Value::Int(2));
    expect_eq(i.call("heads", vec![c.clone()]).unwrap(), Value::Int(4));
    expect_eq(i.call("kv_heads", vec![c.clone()]).unwrap(), Value::Int(2));
    expect_eq(i.call("inter", vec![c.clone()]).unwrap(), Value::Int(64));
    expect_eq(i.call("head_dim", vec![c.clone()]).unwrap(), Value::Int(8));
    expect_eq(
        i.call("theta", vec![c.clone()]).unwrap(),
        Value::Float(10000.0),
    );
    expect_eq(i.call("eps", vec![c.clone()]).unwrap(), Value::Float(1e-5));
    expect_eq(i.call("vocab", vec![c.clone()]).unwrap(), Value::Int(64));
    expect_eq(
        i.call("maxpos", vec![c.clone()]).unwrap(),
        Value::some(Value::Int(512)),
    );
    expect_eq(i.call("tied", vec![c.clone()]).unwrap(), Value::Bool(true));
    expect_eq(
        i.call("eos", vec![c.clone()]).unwrap(),
        Value::some(Value::Int(2)),
    );
    assert!(matches!(
        i.call("rope", vec![c]).unwrap(),
        Value::Native(telvax_runtime::Native::Json(_))
    ));

    let cases: Vec<(serde_json::Value, &str)> = vec![
        (
            tiny_config("GPT2LMHeadModel"),
            "unsupported architecture `GPT2LMHeadModel`; supported: Qwen2ForCausalLM, LlamaForCausalLM",
        ),
        (
            {
                let mut c = tiny_config("LlamaForCausalLM");
                c["num_key_value_heads"] = serde_json::json!(3);
                c
            },
            "num_attention_heads 4 is not divisible by num_key_value_heads 3",
        ),
        (
            {
                let mut c = tiny_config("LlamaForCausalLM");
                c["head_dim"] = serde_json::json!(16);
                c
            },
            "head_dim 16 * num_attention_heads 4 does not match hidden_size 32",
        ),
        (
            {
                let mut c = tiny_config("LlamaForCausalLM");
                c["rope_scaling"]["rope_type"] = serde_json::json!("yarn");
                c
            },
            "unsupported rope_scaling.rope_type `yarn`",
        ),
        (
            {
                let mut c = tiny_config("LlamaForCausalLM");
                c["vocab_size"] = serde_json::json!(0);
                c
            },
            "vocab_size must be positive",
        ),
        (
            {
                let mut c = tiny_config("LlamaForCausalLM");
                c["rms_norm_eps"] = serde_json::json!(0.0);
                c
            },
            "rms_norm_eps must be positive",
        ),
    ];
    for (cfg, want) in cases {
        std::fs::write(&path, cfg.to_string()).unwrap();
        let got = err_text(i.call("config", vec![arg.clone()]).unwrap());
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
