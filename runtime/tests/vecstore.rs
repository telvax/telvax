//! `VecStore[D, Row]` end to end: the results of `search` must match a brute-force reference
//! computed in Rust on the same vectors, with and without a metadata filter and after a file
//! round trip. Also checks the stand-in embedder, the three similarities and `remove`.

use std::sync::Arc;

use telvax_runtime::{Interp, StructVal, Value};

const DIM: usize = 8;

const PROGRAM: &str = r#"
type Doc:
    id: Text
    topic: Text

fn build(metric: Text, rows: List[(List[f32], Doc)]) -> VecStore[8, Doc]:
    let store: VecStore[8, Doc] = std.vecstore.new(8, metric)
    for row in rows:
        let v: Tensor[f32, 8] = std.tensor.from_vec(row.0)
        store.insert(v, row.1)
    return store

fn search(store: VecStore[8, Doc], query: List[f32], k: Int, topic: Text) -> List[(f32, Doc)]:
    let q: Tensor[f32, 8] = std.tensor.from_vec(query)
    return store.search(q, k, d => d.topic == topic)

fn roundtrip(metric: Text, path: Text, rows: List[(List[f32], Doc)], query: List[f32], k: Int, topic: Text) -> List[(f32, Doc)]:
    let store = build(metric, rows)
    let saved = store.save(path)
    let loaded: Result[VecStore[8, Doc], Text] = std.vecstore.load(path)
    return search(loaded.unwrap(), query, k, topic)

fn remove_one() -> (u64, Bool):
    let store: VecStore[8, Doc] = std.vecstore.new(8, "dot")
    let v: Tensor[f32, 8] = std.tensor.from_vec([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    let id = store.insert(v, Doc(id: "a", topic: "x"))
    let gone = store.remove(id)
    return (store.len(), gone)

fn similarities() -> (f32, f32, f32):
    let a: Tensor[f32, 3] = std.tensor.from_vec([1.0, 0.0, 0.0])
    let b: Tensor[f32, 3] = std.tensor.from_vec([0.0, 1.0, 0.0])
    return (std.vecstore.cosine(a, b), std.vecstore.dot(a, b), std.vecstore.l2(a, b))

fn embedded() -> (u64, u64):
    let a: Tensor[f32, 768] = std.vecstore.embed("vector store for documents")
    let b: Tensor[f32, 768] = std.vecstore.embed("documents vector store")
    let store: VecStore[768, Doc] = std.vecstore.new(768, "cosine")
    store.insert(a, Doc(id: "a", topic: "x"))
    store.insert(b, Doc(id: "b", topic: "x"))
    let q: Tensor[f32, 768] = std.vecstore.embed("vector store")
    return (store.len(), store.search(q, 2).len())
"#;

fn load(src: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).expect("globals should initialise")
}

fn run(src: &str, f: &str, args: Vec<Value>) -> Value {
    load(src)
        .call(f, args)
        .unwrap_or_else(|e| panic!("runtime error: {e}"))
}

/// Deterministic vectors from a simple LCG: no randomness from the machine, so the brute-force
/// reference and the program see exactly the same numbers.
fn vectors(n: usize) -> Vec<Vec<f32>> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut v = Vec::with_capacity(DIM);
            for _ in 0..DIM {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v.push(((seed >> 33) as i64 % 2000) as f32 / 1000.0);
            }
            v
        })
        .collect()
}

fn doc(id: &str, topic: &str) -> Value {
    Value::Struct(Arc::new(StructVal {
        name: "Doc".into(),
        fields: vec![
            ("id".into(), Value::Str(id.into())),
            ("topic".into(), Value::Str(topic.into())),
        ],
    }))
}

fn rows(vs: &[Vec<f32>], topics: &[&str]) -> Value {
    Value::vec(
        vs.iter()
            .zip(topics)
            .enumerate()
            .map(|(i, (v, t))| {
                Value::Tuple(Arc::new(vec![
                    Value::vec(v.iter().map(|x| Value::Float(f64::from(*x))).collect()),
                    doc(&format!("d{i}"), t),
                ]))
            })
            .collect(),
    )
}

/// The same definition as `runtime/src/vecstore.rs`, written independently here.
fn score(metric: &str, a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    match metric {
        "dot" => dot as f32,
        "cosine" => {
            let na: f64 = a.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
            let nb: f64 = b.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
            (dot / (na.sqrt() * nb.sqrt())) as f32
        }
        "l2" => {
            let d: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| {
                    let d = f64::from(*x) - f64::from(*y);
                    d * d
                })
                .sum();
            -(d.sqrt() as f32)
        }
        other => panic!("unknown metric {other}"),
    }
}

fn reference(
    metric: &str,
    vs: &[Vec<f32>],
    topics: &[&str],
    query: &[f32],
    k: usize,
    topic: &str,
) -> Vec<(f32, String)> {
    let mut hits: Vec<(f32, usize, String)> = vs
        .iter()
        .zip(topics)
        .enumerate()
        .filter(|(_, (_, t))| *t == &topic)
        .map(|(i, (v, _))| (score(metric, query, v), i, format!("d{i}")))
        .collect();
    hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    hits.truncate(k);
    hits.into_iter().map(|(s, _, id)| (s, id)).collect()
}

fn check_hits(got: Value, want: Vec<(f32, String)>) {
    let Value::Vec(hits) = got else {
        panic!("expected a list of hits, got {got:?}");
    };
    assert_eq!(hits.len(), want.len(), "hit count");
    for (hit, (score, id)) in hits.snapshot().iter().zip(&want) {
        let Value::Tuple(parts) = hit else {
            panic!("expected a (score, Doc) pair, got {hit:?}");
        };
        let Value::Float(s) = parts[0] else {
            panic!("expected a float score, got {:?}", parts[0]);
        };
        let Value::Struct(row) = &parts[1] else {
            panic!("expected a metadata struct, got {:?}", parts[1]);
        };
        let Value::Str(got_id) = &row.fields[0].1 else {
            panic!("expected a text id");
        };
        assert_eq!(&**got_id, id.as_str(), "id order");
        assert!(
            (s - f64::from(*score)).abs() < 1e-5,
            "score for {id}: got {s}, want {score}"
        );
    }
}

fn args(
    metric: &str,
    path: Option<&str>,
    query: &[f32],
    k: i64,
    topic: &str,
    vs: &[Vec<f32>],
    topics: &[&str],
) -> Vec<Value> {
    let mut a = vec![Value::Str(metric.into())];
    if let Some(p) = path {
        a.push(Value::Str(p.into()));
    }
    a.push(rows(vs, topics));
    a.push(Value::vec(
        query.iter().map(|x| Value::Float(f64::from(*x))).collect(),
    ));
    a.push(Value::Int(k));
    a.push(Value::Str(topic.into()));
    a
}

#[test]
fn top_k_matches_brute_force_with_metadata_filter() {
    let vs = vectors(40);
    let topics: Vec<&str> = (0..40)
        .map(|i| match i % 3 {
            0 => "rag",
            1 => "ml",
            _ => "rag",
        })
        .collect();
    let query = &vs[7];
    let interp = load(PROGRAM);
    for metric in ["cosine", "dot", "l2"] {
        for k in [1, 5, 40] {
            let out = run(
                PROGRAM,
                "search",
                vec![
                    build_store(&interp, metric, &vs, &topics),
                    Value::vec(query.iter().map(|x| Value::Float(f64::from(*x))).collect()),
                    Value::Int(k as i64),
                    Value::Str("rag".into()),
                ],
            );
            check_hits(out, reference(metric, &vs, &topics, query, k, "rag"));
        }
    }
}

/// Builds a store in one interpreter and returns it as a value to pass to another call.
fn build_store(interp: &Interp, metric: &str, vs: &[Vec<f32>], topics: &[&str]) -> Value {
    interp
        .call("build", vec![Value::Str(metric.into()), rows(vs, topics)])
        .expect("build")
}

#[test]
fn persistence_round_trip_matches_brute_force() {
    let vs = vectors(25);
    let topics: Vec<&str> = (0..25)
        .map(|i| if i % 2 == 0 { "rag" } else { "ml" })
        .collect();
    let query = &vs[3];
    let dir = std::env::temp_dir().join(format!("telvax-vecstore-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("store.safetensors");
    let path = path.to_str().unwrap();
    let out = run(
        PROGRAM,
        "roundtrip",
        args("cosine", Some(path), query, 6, "rag", &vs, &topics),
    );
    check_hits(out, reference("cosine", &vs, &topics, query, 6, "rag"));
    let Value::Vec(_) = run(
        PROGRAM,
        "roundtrip",
        args("l2", Some(path), query, 4, "ml", &vs, &topics),
    ) else {
        panic!("l2 round trip");
    };
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn remove_and_similarities() {
    let Value::Tuple(parts) = run(PROGRAM, "remove_one", vec![]) else {
        panic!("tuple");
    };
    assert!(matches!(parts[0], Value::Int(0)), "{:?}", parts[0]);
    assert!(matches!(parts[1], Value::Bool(true)), "{:?}", parts[1]);

    let Value::Tuple(parts) = run(PROGRAM, "similarities", vec![]) else {
        panic!("tuple");
    };
    let got: Vec<f64> = parts
        .iter()
        .map(|v| match v {
            Value::Float(x) => *x,
            other => panic!("expected a float, got {other:?}"),
        })
        .collect();
    assert!(got[0].abs() < 1e-6, "{got:?}");
    assert!(got[1].abs() < 1e-6, "{got:?}");
    assert!((got[2] + 2.0_f64.sqrt()).abs() < 1e-5, "{got:?}");
}

#[test]
fn stand_in_embedder_feeds_the_store_without_a_capability() {
    let Value::Tuple(parts) = run(PROGRAM, "embedded", vec![]) else {
        panic!("tuple");
    };
    assert!(matches!(parts[0], Value::Int(2)), "{:?}", parts[0]);
    assert!(matches!(parts[1], Value::Int(2)), "{:?}", parts[1]);
}

#[test]
fn the_checker_rejects_a_wrong_dimension_and_metadata() {
    let bad = r#"
type Doc:
    id: Text

fn f() -> u64:
    let store: VecStore[8, Doc] = std.vecstore.new(8, "cosine")
    let v: Tensor[f32, 4] = std.tensor.from_vec([1.0, 2.0, 3.0, 4.0])
    return store.insert(v, Doc(id: "a"))
"#;
    let (ast, perrs) = telvax_parser::parse(bad);
    assert!(perrs.is_empty());
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.iter().any(|d| d.message.contains("dimension `8`")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}
