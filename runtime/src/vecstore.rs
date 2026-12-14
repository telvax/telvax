//! `std.vecstore`: a typed vector store for RAG, with local persistence and metadata filters.
//!
//! A store holds `f32` vectors of one declared dimension and one metadata value (a struct of scalar
//! fields) per vector. It needs no service and no capability to be built or queried. The bytes on
//! disk are a safetensors file: the vectors are an `F32` tensor named `vectors`, and `__metadata__`
//! holds the dimension, the similarity, the row type and the metadata rows as tagged JSON.

use std::sync::{Arc, Mutex};

use serde_json::{Map as JsonMap, Value as Json, json};
use telvax_hir::Ty;
use telvax_hir::stdlib::EMBEDDING_DIM;

use crate::interp::{Interp, RuntimeError};
use crate::std_impl::embed_text;
use crate::value::{Native, StructVal, TensorVal, Value};

type Res = Result<Value, RuntimeError>;

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

const FORMAT: &str = "telvax-vecstore";
const VERSION: u32 = 1;
const MAX_HEADER: u64 = 100 << 20;
/// A dimension above this would allocate more than a program is likely to mean by mistake.
const MAX_DIM: usize = 1 << 20;

/// The similarity used to order a search. `L2` is the negative distance, so a larger score always
/// means a closer vector and all three metrics sort the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    Cosine,
    Dot,
    L2,
}

impl Metric {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "cosine" => Ok(Self::Cosine),
            "dot" => Ok(Self::Dot),
            "l2" => Ok(Self::L2),
            other => Err(format!(
                "unknown similarity `{other}`; write `cosine`, `dot` or `l2`"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Dot => "dot",
            Self::L2 => "l2",
        }
    }

    fn score(self, a: &[f32], b: &[f32]) -> f32 {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        match self {
            Self::Dot => dot as f32,
            Self::Cosine => {
                let na: f64 = a.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
                let nb: f64 = b.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
                let denom = na.sqrt() * nb.sqrt();
                if denom == 0.0 {
                    0.0
                } else {
                    (dot / denom) as f32
                }
            }
            Self::L2 => {
                let sum: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| {
                        let d = f64::from(*x) - f64::from(*y);
                        d * d
                    })
                    .sum();
                -(sum.sqrt() as f32)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Entry {
    id: u64,
    vector: Vec<f32>,
    meta: Value,
}

#[derive(Debug, Default)]
struct State {
    entries: Vec<Entry>,
    next_id: u64,
    /// The name of the metadata struct, saved in the file so loading can rebuild it.
    row_type: String,
}

/// A store behind an `Arc`, so a clone of the `Value` sees the same rows.
#[derive(Debug)]
pub struct VecStoreVal {
    dim: usize,
    metric: Metric,
    state: Mutex<State>,
}

impl VecStoreVal {
    fn new(dim: usize, metric: Metric) -> Self {
        Self {
            dim,
            metric,
            state: Mutex::new(State::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn len(&self) -> usize {
        self.lock().entries.len()
    }

    fn insert(&self, vector: Vec<f32>, meta: Value) -> Result<u64, RuntimeError> {
        if vector.len() != self.dim {
            return err(format!(
                "a vector of dimension {} is needed, found {}",
                self.dim,
                vector.len()
            ));
        }
        if !matches!(meta, Value::Struct(_)) {
            return err(format!(
                "the metadata must be a struct of scalar fields, found {}",
                meta.type_name()
            ));
        }
        let Value::Struct(meta_struct) = &meta else {
            unreachable!()
        };
        let mut state = self.lock();
        if state.row_type.is_empty() {
            state.row_type = meta_struct.name.clone();
        }
        let id = state.next_id;
        state.next_id += 1;
        state.entries.push(Entry { id, vector, meta });
        Ok(id)
    }

    fn remove(&self, id: u64) -> bool {
        let mut state = self.lock();
        let before = state.entries.len();
        state.entries.retain(|e| e.id != id);
        state.entries.len() != before
    }

    /// The top `k` scores and metadata. Ties are broken by insertion id, so the order is
    /// deterministic for a given sequence of inserts.
    fn search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Value>,
        interp: Option<&Interp>,
    ) -> Result<Vec<(f32, Value)>, RuntimeError> {
        if query.len() != self.dim {
            return err(format!(
                "a query of dimension {} is needed, found {}",
                self.dim,
                query.len()
            ));
        }
        let state = self.lock();
        let mut hits: Vec<(f32, u64, Value)> = Vec::new();
        for e in &state.entries {
            if let Some(f) = filter {
                let interp =
                    interp.ok_or_else(|| RuntimeError::new("no interpreter for filter"))?;
                let keep = interp.apply(f, vec![e.meta.clone()])?;
                let Value::Bool(keep) = keep else {
                    return err(format!(
                        "the filter must return Bool, found {}",
                        keep.type_name()
                    ));
                };
                if !keep {
                    continue;
                }
            }
            hits.push((self.metric.score(query, &e.vector), e.id, e.meta.clone()));
        }
        hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        hits.truncate(k);
        Ok(hits.into_iter().map(|(s, _, m)| (s, m)).collect())
    }
}

fn want_dim(v: &Value) -> Result<usize, RuntimeError> {
    match v {
        Value::Int(i) if *i > 0 && *i <= MAX_DIM as i64 => Ok(*i as usize),
        Value::Int(i) => err(format!(
            "a vector dimension must be from 1 to {MAX_DIM}, found {i}"
        )),
        other => err(format!(
            "a vector dimension must be an integer, found {other}"
        )),
    }
}

fn want_str(v: &Value) -> Result<&str, RuntimeError> {
    match v {
        Value::Str(s) => Ok(s),
        other => err(format!("expected Text, found {}", other.type_name())),
    }
}

fn want_id(v: &Value) -> Result<u64, RuntimeError> {
    match v {
        Value::Int(i) if *i >= 0 => Ok(*i as u64),
        other => err(format!("expected a non-negative id, found {other}")),
    }
}

fn want_n(v: &Value) -> Result<usize, RuntimeError> {
    match v {
        Value::Int(i) if *i >= 0 => Ok(*i as usize),
        other => err(format!("expected a non-negative integer, found {other}")),
    }
}

fn want_vector(v: &Value) -> Result<Vec<f32>, RuntimeError> {
    match v {
        Value::Tensor(t) => Ok(t.to_f32_vec()),
        other => err(format!(
            "expected a Tensor[f32, D] vector, found {}",
            other.type_name()
        )),
    }
}

fn want_store(v: &Value) -> Result<&Arc<VecStoreVal>, RuntimeError> {
    match v {
        Value::Native(Native::VecStore(s)) => Ok(s),
        other => err(format!("expected a VecStore, found {}", other.type_name())),
    }
}

fn float(score: f32) -> Value {
    Value::Float(f64::from(score))
}

fn ok(v: Value) -> Res {
    Ok(Value::Ok(Box::new(v)))
}

fn fail(text: impl Into<String>) -> Res {
    Ok(Value::Err(Box::new(Value::Str(text.into().into()))))
}

// ---- persistence: a safetensors file with tagged metadata rows in its header ---------------

/// A field of a metadata row: the scalar types a table column can have.
fn tag(v: &Value) -> Result<Json, String> {
    match v {
        Value::Bool(b) => Ok(json!({ "bool": b })),
        Value::Int(i) => Ok(json!({ "int": i })),
        Value::Float(x) if x.is_finite() => Ok(json!({ "float": x })),
        Value::Float(x) => Ok(json!({ "float": x.to_string() })),
        Value::Str(s) => Ok(json!({ "text": &**s })),
        other => Err(format!(
            "a metadata field must be a number, a Bool or a Text, found {}",
            other.type_name()
        )),
    }
}

fn untag(j: &Json) -> Result<Value, String> {
    if let Some(b) = j.get("bool").and_then(Json::as_bool) {
        return Ok(Value::Bool(b));
    }
    if let Some(i) = j.get("int").and_then(Json::as_i64) {
        return Ok(Value::Int(i));
    }
    if let Some(x) = j.get("float") {
        let f = match x {
            Json::Number(n) => n.as_f64(),
            Json::String(s) => s.parse().ok(),
            _ => None,
        };
        return f.map(Value::Float).ok_or_else(|| "bad float field".into());
    }
    if let Some(s) = j.get("text").and_then(Json::as_str) {
        return Ok(Value::Str(s.into()));
    }
    Err("bad metadata field in the file".into())
}

pub(crate) fn to_bytes(store: &VecStoreVal) -> Result<Vec<u8>, String> {
    let state = store.lock();
    let mut rows = Vec::new();
    let mut data = Vec::with_capacity(state.entries.len() * store.dim * 4);
    for e in &state.entries {
        let Value::Struct(s) = &e.meta else {
            return Err("metadata must be a struct".into());
        };
        let mut fields = JsonMap::new();
        for (name, v) in &s.fields {
            fields.insert(name.clone(), tag(v)?);
        }
        rows.push(json!({ "id": e.id, "fields": fields }));
        for x in &e.vector {
            data.extend_from_slice(&x.to_le_bytes());
        }
    }
    let mut header = JsonMap::new();
    header.insert(
        "__metadata__".into(),
        json!({
            "format": FORMAT,
            "version": VERSION.to_string(),
            "dim": store.dim,
            "metric": store.metric.name(),
            "row_type": &state.row_type,
            "rows": rows,
        }),
    );
    header.insert(
        "vectors".into(),
        json!({
            "dtype": "F32",
            "shape": [state.entries.len(), store.dim],
            "data_offsets": [0, data.len()],
        }),
    );
    let mut head = Json::Object(header).to_string().into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    out.extend_from_slice(&data);
    Ok(out)
}

struct Loaded {
    dim: usize,
    metric: Metric,
    row_type: String,
    entries: Vec<Entry>,
}

fn from_bytes(bytes: &[u8]) -> Result<Loaded, String> {
    let bad = |why: &str| format!("not a Telvax vector store: {why}");
    if bytes.len() < 8 {
        return Err(bad("it is too short"));
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
    if n > MAX_HEADER || 8 + n > bytes.len() as u64 {
        return Err(bad(
            "the header length is wrong (the file is damaged or cut short)",
        ));
    }
    let Json::Object(mut head) = serde_json::from_slice::<Json>(&bytes[8..8 + n as usize])
        .map_err(|_| bad("the header is not JSON"))?
    else {
        return Err(bad("the header is not an object"));
    };
    let meta = match head.remove("__metadata__") {
        Some(Json::Object(m)) => m,
        _ => return Err(bad("it has no Telvax metadata")),
    };
    if meta.get("format").and_then(Json::as_str) != Some(FORMAT) {
        return Err(bad("its format is not `telvax-vecstore`"));
    }
    let version: u32 = meta
        .get("version")
        .and_then(Json::as_str)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| bad("it has no version"))?;
    if version > VERSION {
        return Err(format!(
            "the vector store file is of format version {version}, written by a newer Telvax; this one reads version {VERSION}"
        ));
    }
    let dim = meta
        .get("dim")
        .and_then(Json::as_u64)
        .and_then(|d| usize::try_from(d).ok())
        .filter(|d| *d > 0 && *d <= MAX_DIM)
        .ok_or_else(|| bad("it has no valid dimension"))?;
    let metric = Metric::parse(
        meta.get("metric")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("it has no similarity"))?,
    )
    .map_err(|e| bad(&e))?;
    let row_type = meta.get("row_type").and_then(Json::as_str).unwrap_or("Row");
    let rows = meta
        .get("rows")
        .and_then(Json::as_array)
        .ok_or_else(|| bad("it has no metadata rows"))?;
    let tensor = head
        .get("vectors")
        .ok_or_else(|| bad("it has no `vectors` tensor"))?;
    if tensor["dtype"].as_str() != Some("F32") {
        return Err(bad("the vectors are not F32"));
    }
    let shape: Vec<usize> = tensor["shape"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(Json::as_u64)
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_default();
    let (Some(a), Some(b)) = (
        tensor["data_offsets"][0].as_u64(),
        tensor["data_offsets"][1].as_u64(),
    ) else {
        return Err(bad("the vectors have no offsets"));
    };
    let data = &bytes[8 + n as usize..];
    if shape != [rows.len(), dim]
        || a != 0
        || b as usize > data.len()
        || b as usize != rows.len() * dim * 4
    {
        return Err(bad("the vectors do not match the metadata rows"));
    }
    let mut entries = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let id = row["id"].as_u64().ok_or_else(|| bad("a row has no id"))?;
        let mut fields = Vec::new();
        for (name, field) in row["fields"]
            .as_object()
            .ok_or_else(|| bad("a row has no fields"))?
        {
            fields.push((name.clone(), untag(field).map_err(|e| bad(&e))?));
        }
        let vector = data[i * dim * 4..(i + 1) * dim * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        entries.push(Entry {
            id,
            vector,
            meta: Value::Struct(Arc::new(StructVal {
                name: row_type.to_string(),
                fields,
            })),
        });
    }
    Ok(Loaded {
        dim,
        metric,
        row_type: row_type.to_string(),
        entries,
    })
}

// ---- std::vecstore ------------------------------------------------------------------------

pub(crate) fn call(interp: &Interp, path: &str, args: &[Value], _result: &Ty) -> Res {
    let name = path.strip_prefix("std::vecstore::").unwrap_or(path);
    match name {
        "new" => {
            if args.len() != 2 {
                return err(format!("new takes 2 arguments, found {}", args.len()));
            }
            let dim = want_dim(&args[0])?;
            let metric = Metric::parse(want_str(&args[1])?).map_err(RuntimeError::new)?;
            Ok(Value::Native(Native::VecStore(Arc::new(VecStoreVal::new(
                dim, metric,
            )))))
        }
        "embed" => {
            if args.len() != 1 {
                return err(format!("embed takes 1 argument, found {}", args.len()));
            }
            let v = embed_text(want_str(&args[0])?);
            Ok(Value::Tensor(Arc::new(TensorVal::from_f32(
                vec![EMBEDDING_DIM as usize],
                v,
            ))))
        }
        "insert" => {
            if args.len() != 3 {
                return err(format!("insert takes 3 arguments, found {}", args.len()));
            }
            let store = want_store(&args[0])?;
            let id = store.insert(want_vector(&args[1])?, args[2].clone())?;
            Ok(Value::Int(id as i64))
        }
        "remove" => {
            if args.len() != 2 {
                return err(format!("remove takes 2 arguments, found {}", args.len()));
            }
            let store = want_store(&args[0])?;
            Ok(Value::Bool(store.remove(want_id(&args[1])?)))
        }
        "len" => {
            if args.len() != 1 {
                return err(format!("len takes 1 argument, found {}", args.len()));
            }
            Ok(Value::Int(want_store(&args[0])?.len() as i64))
        }
        "metric" => {
            if args.len() != 1 {
                return err(format!("metric takes 1 argument, found {}", args.len()));
            }
            let name = want_store(&args[0])?.metric.name();
            Ok(Value::Str(name.into()))
        }
        "dim" => {
            if args.len() != 1 {
                return err(format!("dim takes 1 argument, found {}", args.len()));
            }
            Ok(Value::Int(want_store(&args[0])?.dim as i64))
        }
        "search" => {
            if args.len() != 3 && args.len() != 4 {
                return err(format!(
                    "search takes 3 or 4 arguments, found {}",
                    args.len()
                ));
            }
            let store = want_store(&args[0])?;
            let query = want_vector(&args[1])?;
            let k = want_n(&args[2])?;
            let filter = if args.len() == 4 {
                match &args[3] {
                    Value::Closure(_) => Some(&args[3]),
                    other => return err(format!("the filter must be a closure, found {other}")),
                }
            } else {
                None
            };
            let hits = store.search(&query, k, filter, Some(interp))?;
            Ok(Value::vec(
                hits.into_iter()
                    .map(|(s, m)| Value::Tuple(Arc::new(vec![float(s), m])))
                    .collect(),
            ))
        }
        "save" => {
            if args.len() != 2 {
                return err(format!("save takes 2 arguments, found {}", args.len()));
            }
            let store = want_store(&args[0])?;
            let path = want_str(&args[1])?;
            match to_bytes(store).and_then(|b| std::fs::write(path, b).map_err(|e| e.to_string())) {
                Ok(()) => ok(Value::Unit),
                Err(e) => fail(e),
            }
        }
        "load" => {
            if args.len() != 1 {
                return err(format!("load takes 1 argument, found {}", args.len()));
            }
            let path = want_str(&args[0])?;
            let loaded = std::fs::read(path)
                .map_err(|e| e.to_string())
                .and_then(|b| from_bytes(&b));
            match loaded {
                Ok(Loaded {
                    dim,
                    metric,
                    row_type,
                    entries,
                }) => {
                    let store = VecStoreVal::new(dim, metric);
                    let mut state = store.lock();
                    state.next_id = entries.iter().map(|e| e.id + 1).max().unwrap_or(0);
                    state.entries = entries;
                    state.row_type = row_type;
                    drop(state);
                    // The annotation names the row type; the runtime value keeps the fields read
                    // from the file, so no code in it is ever run.
                    ok(Value::Native(Native::VecStore(Arc::new(store))))
                }
                Err(e) => fail(e),
            }
        }
        "cosine" | "dot" | "l2" => {
            if args.len() != 2 {
                return err(format!("{name} takes 2 arguments, found {}", args.len()));
            }
            let a = want_vector(&args[0])?;
            let b = want_vector(&args[1])?;
            if a.len() != b.len() {
                return err(format!(
                    "{name} needs two vectors of the same dimension, found {} and {}",
                    a.len(),
                    b.len()
                ));
            }
            let metric = Metric::parse(name).expect("one of three");
            Ok(float(metric.score(&a, &b)))
        }
        other => err(format!("unknown std.vecstore function `{other}`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_and_deterministic_order() {
        let store = VecStoreVal::new(3, Metric::Cosine);
        for (v, tag) in [
            (vec![1.0, 0.0, 0.0], "a"),
            (vec![0.9, 0.1, 0.0], "b"),
            (vec![0.0, 1.0, 0.0], "c"),
        ] {
            store
                .insert(
                    v,
                    Value::Struct(Arc::new(StructVal {
                        name: "Doc".into(),
                        fields: vec![("tag".into(), Value::Str(tag.into()))],
                    })),
                )
                .unwrap();
        }
        let hits = store.search(&[1.0, 0.0, 0.0], 3, None, None).unwrap();
        let tags: Vec<_> = hits
            .iter()
            .map(|(_, v)| match v {
                Value::Struct(s) => match &s.fields[0].1 {
                    Value::Str(t) => t.to_string(),
                    _ => String::new(),
                },
                _ => String::new(),
            })
            .collect();
        assert_eq!(tags, ["a", "b", "c"]);
    }

    #[test]
    fn safetensors_round_trip() {
        let store = VecStoreVal::new(2, Metric::L2);
        store
            .insert(
                vec![1.0, 2.0],
                Value::Struct(Arc::new(StructVal {
                    name: "Doc".into(),
                    fields: vec![
                        ("title".into(), Value::Str("hello".into())),
                        ("n".into(), Value::Int(7)),
                    ],
                })),
            )
            .unwrap();
        let bytes = to_bytes(&store).unwrap();
        let loaded = from_bytes(&bytes).unwrap();
        assert_eq!(loaded.row_type, "Doc");
        assert_eq!(loaded.dim, 2);
        assert_eq!(loaded.metric, Metric::L2);
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries[0].vector, [1.0, 2.0]);
        let Value::Struct(s) = &loaded.entries[0].meta else {
            panic!("a struct");
        };
        assert_eq!(s.name, "Doc");
        assert_eq!(s.fields.len(), 2);
    }
}
