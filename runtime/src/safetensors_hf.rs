//! Hugging Face safetensors and sharded-index reader (RFC 0052, #626).
//!
//! `std.model.load` keeps its Telvax-metadata format; these entry points never require
//! `__metadata__` and never fall back to another format. Only JSON headers and raw little-endian
//! tensor bytes are read: nothing in a file is ever executed.

use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path};
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, UInt16Array};
use serde_json::Value as Json;

use crate::value::{MapKey, TensorVal, Value};

/// The header-length cap of the safetensors format (100 MiB), in bytes.
const MAX_HEADER_LEN: u64 = 104_857_600;
const LOAD: &str = "std.model.load_safetensors";
const SHARDED: &str = "std.model.load_sharded";
const SUPPORTED: &str = "F32, F16, BF16, F64, I64, I32, BOOL";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HfDtype {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    Bool,
}

impl HfDtype {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F64" => Self::F64,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "BOOL" => Self::Bool,
            _ => return None,
        })
    }

    fn elem_size(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Bool => 1,
        }
    }
}

/// A shared-tensor alias referencing another tensor or shard.
#[derive(Debug, Clone)]
struct Alias {
    location: String,
    dtype: HfDtype,
    shape: Vec<usize>,
    target: Option<String>,
}

/// The tensors of one safetensors file plus its unresolved shared aliases.
#[derive(Debug, Default)]
struct Shard {
    tensors: BTreeMap<String, Arc<TensorVal>>,
    aliases: Vec<(String, Alias)>,
}

/// Parse a JSON object, rejecting repeated keys. `serde_json::Value` would silently keep the last.
fn unique_object(text: &str, what: &str) -> Result<Vec<(String, Json)>, String> {
    use serde::de::{self, MapAccess, Visitor};

    struct ObjVisitor(String);
    impl<'de> Visitor<'de> for ObjVisitor {
        type Value = Vec<(String, Json)>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a JSON object ({})", self.0)
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut out = Vec::new();
            while let Some((key, value)) = map.next_entry::<String, Json>()? {
                if out.iter().any(|(prev, _)| *prev == key) {
                    return Err(de::Error::custom(format!(
                        "duplicate key `{key}` in {}",
                        self.0
                    )));
                }
                out.push((key, value));
            }
            Ok(out)
        }
    }
    let mut de = serde_json::Deserializer::from_str(text);
    serde::Deserializer::deserialize_map(&mut de, ObjVisitor(what.to_string()))
        .map_err(|e| format!("{e}"))
}

fn shape_of(v: &Json, name: &str, prefix: &str) -> Result<Vec<usize>, String> {
    let Some(arr) = v.as_array() else {
        return Err(format!("{prefix}: tensor `{name}` has no shape array"));
    };
    arr.iter()
        .map(|d| {
            d.as_u64()
                .and_then(|d| usize::try_from(d).ok())
                .ok_or_else(|| format!("{prefix}: tensor `{name}` has an invalid shape {arr:?}"))
        })
        .collect()
}

fn json_str<'a>(v: &'a Json, field: &str) -> Option<&'a str> {
    v.get(field).and_then(Json::as_str)
}

fn parse_alias(name: &str, entry: &Json, prefix: &str) -> Result<Alias, String> {
    let location = json_str(entry, "__location__")
        .ok_or_else(|| format!("{prefix}: tensor `{name}` has no `__location__`"))?
        .to_string();
    let dtype = json_str(entry, "__dtype__")
        .ok_or_else(|| format!("{prefix}: alias `{name}` has no `__dtype__`"))?;
    let dtype = HfDtype::parse(dtype).ok_or_else(|| {
        format!("{prefix}: unsupported dtype `{dtype}` for tensor `{name}`; supported: {SUPPORTED}")
    })?;
    let shape = shape_of(&entry["__shape__"], name, prefix)?;
    let target = json_str(entry, "__target__")
        .or_else(|| json_str(entry, "__name__"))
        .map(str::to_string);
    Ok(Alias {
        location,
        dtype,
        shape,
        target,
    })
}

/// Build a tensor from raw little-endian bytes, rounding into its declared dtype.
fn tensor_from_bytes(
    dtype: HfDtype,
    shape: Vec<usize>,
    bytes: &[u8],
    name: &str,
    prefix: &str,
) -> Result<Arc<TensorVal>, String> {
    let half = match dtype {
        HfDtype::F16 => Some(crate::value::HalfKind::F16),
        HfDtype::BF16 => Some(crate::value::HalfKind::BF16),
        _ => None,
    };
    let arr: ArrayRef = match dtype {
        HfDtype::F32 => Arc::new(arrow::array::Float32Array::from(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        )),
        HfDtype::F64 => Arc::new(arrow::array::Float64Array::from(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        )),
        HfDtype::I64 => Arc::new(arrow::array::Int64Array::from(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        )),
        HfDtype::I32 => Arc::new(arrow::array::Int32Array::from(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        )),
        HfDtype::F16 | HfDtype::BF16 => {
            let bits: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Arc::new(UInt16Array::from(bits))
        }
        HfDtype::Bool => {
            let mut vals = Vec::with_capacity(bytes.len());
            for b in bytes {
                if *b > 1 {
                    return Err(format!(
                        "{prefix}: tensor `{name}` has a BOOL byte {b}, expected 0 or 1"
                    ));
                }
                vals.push(*b == 1);
            }
            Arc::new(BooleanArray::from(vals))
        }
    };
    let t = TensorVal {
        shape,
        array: arr,
        half,
    };
    if t.len() != bytes.len() / dtype.elem_size() {
        return Err(format!(
            "{prefix}: tensor `{name}` has an invalid byte length"
        ));
    }
    Ok(Arc::new(t))
}

fn parse_shard_bytes(bytes: &[u8], prefix: &str) -> Result<Shard, String> {
    if bytes.len() < 8 {
        return Err(format!(
            "{prefix}: file is too short for a safetensors header"
        ));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
    if header_len > MAX_HEADER_LEN {
        return Err(format!(
            "{prefix}: header length {header_len} exceeds limit {MAX_HEADER_LEN}"
        ));
    }
    let data_start = 8usize
        .checked_add(header_len as usize)
        .ok_or_else(|| format!("{prefix}: header length {header_len} exceeds file length"))?;
    if data_start > bytes.len() {
        return Err(format!(
            "{prefix}: header length {header_len} exceeds file length {}",
            bytes.len()
        ));
    }
    let header_text = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|e| format!("{prefix}: invalid JSON header: {e}"))?;
    let entries = unique_object(header_text, "safetensors header")
        .map_err(|e| format!("{prefix}: invalid JSON header: {e}"))?;
    let data = &bytes[data_start..];
    let mut shard = Shard::default();
    // Sorted occupied ranges, to detect overlapping data offsets across distinct tensors.
    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    let mut by_range: HashMap<(usize, usize), Arc<TensorVal>> = HashMap::new();

    for (name, entry) in entries {
        if name == "__metadata__" {
            continue;
        }
        let Json::Object(_) = &entry else {
            return Err(format!(
                "{prefix}: tensor `{name}` header entry is not an object"
            ));
        };
        if entry.get("__location__").is_some() {
            shard
                .aliases
                .push((name.clone(), parse_alias(&name, &entry, prefix)?));
            continue;
        }
        let dtype_name = json_str(&entry, "dtype")
            .ok_or_else(|| format!("{prefix}: tensor `{name}` has no dtype"))?;
        let Some(dtype) = HfDtype::parse(dtype_name) else {
            return Err(format!(
                "{prefix}: unsupported dtype `{dtype_name}` for tensor `{name}`; supported: {SUPPORTED}"
            ));
        };
        let shape = shape_of(&entry["shape"], &name, prefix)?;
        let (begin, end) = entry
            .get("data_offsets")
            .and_then(Json::as_array)
            .and_then(|a| Some((a.first()?.as_i64()?, a.get(1)?.as_i64()?)))
            .ok_or_else(|| format!("{prefix}: tensor `{name}` has invalid data_offsets"))?;
        if begin < 0 || end < begin || end as u64 > data.len() as u64 {
            return Err(format!(
                "{prefix}: tensor `{name}` data offsets [{begin}, {end}] exceed file length {}",
                data.len()
            ));
        }
        let (begin, end) = (begin as usize, end as usize);
        let count = shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d));
        let expected = count.and_then(|c| c.checked_mul(dtype.elem_size()));
        if expected != Some(end - begin) {
            return Err(format!(
                "{prefix}: tensor `{name}` shape {:?} does not match data byte length {}",
                shape,
                end - begin
            ));
        }
        let tensor = if let Some(shared) = by_range.get(&(begin, end)) {
            // Two headers describing the same storage: share the buffer instead of copying.
            if shared.shape != shape || dtype_of(shared) != dtype {
                return Err(format!(
                    "{prefix}: tensor `{name}` data offsets [{begin}, {end}] overlap another tensor"
                ));
            }
            Arc::clone(shared)
        } else {
            for (b, e, other) in &ranges {
                if begin < *e && *b < end {
                    return Err(format!(
                        "{prefix}: tensor `{name}` data offsets [{begin}, {end}] overlap tensor `{other}`"
                    ));
                }
            }
            let t = tensor_from_bytes(dtype, shape.clone(), &data[begin..end], &name, prefix)?;
            by_range.insert((begin, end), Arc::clone(&t));
            ranges.push((begin, end, name.clone()));
            t
        };
        shard.tensors.insert(name, tensor);
    }
    ranges.sort_by_key(|(b, _, _)| *b);
    Ok(shard)
}

pub(crate) fn dtype_of(t: &TensorVal) -> HfDtype {
    if let Some(h) = t.half {
        return match h {
            crate::value::HalfKind::F16 => HfDtype::F16,
            crate::value::HalfKind::BF16 => HfDtype::BF16,
        };
    }
    match t.dtype() {
        arrow::datatypes::DataType::Float32 => HfDtype::F32,
        arrow::datatypes::DataType::Float64 => HfDtype::F64,
        arrow::datatypes::DataType::Int64 => HfDtype::I64,
        arrow::datatypes::DataType::Int32 => HfDtype::I32,
        _ => HfDtype::Bool,
    }
}

/// Resolve one alias against the tensors of `shard`, sharing its buffer.
#[allow(clippy::collapsible_if)]
fn resolve_alias(
    name: &str,
    alias: &Alias,
    shard: &Shard,
    prefix: &str,
) -> Result<Arc<TensorVal>, String> {
    let mut candidates: Vec<&Arc<TensorVal>> = Vec::new();
    if let Some(target) = &alias.target {
        if let Some(t) = shard.tensors.get(target) {
            candidates.push(t);
        }
    } else if let Some(t) = shard.tensors.get(name) {
        candidates.push(t);
    }
    if candidates.is_empty() && name == "lm_head.weight" {
        if let Some(t) = shard.tensors.get("model.embed_tokens.weight") {
            candidates.push(t);
        }
    }
    if candidates.is_empty() {
        candidates = shard
            .tensors
            .values()
            .filter(|t| dtype_of(t) == alias.dtype && t.shape == alias.shape)
            .collect();
    }
    let mut matches = candidates
        .into_iter()
        .filter(|t| dtype_of(t) == alias.dtype && t.shape == alias.shape);
    let found = matches.next().ok_or_else(|| {
        format!(
            "{prefix}: alias `{name}` has no matching tensor with dtype {:?} and shape {:?} in `{}`",
            alias.dtype, alias.shape, alias.location
        )
    })?;
    if matches.next().is_some() {
        return Err(format!(
            "{prefix}: alias `{name}` is ambiguous in `{}`; name its target with `__target__`",
            alias.location
        ));
    }
    Ok(Arc::clone(found))
}

/// Read one standalone safetensors file and resolve any shared aliases it declares.
pub(crate) fn load_safetensors(path: &str) -> Result<BTreeMap<String, Arc<TensorVal>>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{LOAD}: cannot read {path}: {e}"))?;
    let mut shard = parse_shard_bytes(&bytes, LOAD)?;
    let dir = Path::new(path).parent().unwrap_or(Path::new("."));
    let aliases = std::mem::take(&mut shard.aliases);
    for (name, alias) in aliases {
        if alias.location.contains('/') || alias.location.ends_with(".safetensors") {
            let shard_path = dir.join(&alias.location);
            let other_bytes = std::fs::read(&shard_path).map_err(|e| {
                format!(
                    "{LOAD}: alias `{name}` points to missing shard `{}`: {e}",
                    alias.location
                )
            })?;
            let other = parse_shard_bytes(&other_bytes, LOAD)?;
            let t = resolve_alias(&name, &alias, &other, LOAD)?;
            shard.tensors.insert(name, t);
        } else if let Some(target) = shard.tensors.get(&alias.location) {
            if dtype_of(target) != alias.dtype || target.shape != alias.shape {
                return Err(format!(
                    "{LOAD}: alias `{name}` does not match `__location__` `{}`",
                    alias.location
                ));
            }
            shard.tensors.insert(name, Arc::clone(target));
        } else {
            return Err(format!(
                "{LOAD}: alias `{name}` points to missing tensor `{}`",
                alias.location
            ));
        }
    }
    Ok(shard.tensors)
}

/// Reject absolute paths and `..` components in shard names from an index file.
fn safe_shard_path(shard: &str) -> Result<(), String> {
    let p = Path::new(shard);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::Prefix(_) | Component::RootDir
            )
        })
        || shard.is_empty()
        || shard.contains('\\')
    {
        return Err(format!(
            "{SHARDED}: path `{shard}` is not inside the model directory"
        ));
    }
    Ok(())
}

/// The raw JSON text of the `weight_map` object, for duplicate-key detection.
fn weight_map_object(text: &str) -> Option<&str> {
    let start = text.find("\"weight_map\"")?;
    let open = text[start..].find('{')? + start;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, c) in text[open..].char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[open..open + i + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse `model.safetensors.index.json` while detecting duplicate `weight_map` keys.
#[allow(clippy::type_complexity)]
fn index_entries(text: &str) -> Result<(Vec<(String, Json)>, Option<u64>), String> {
    let entries = unique_object(text, "model.safetensors.index.json")
        .map_err(|e| format!("{SHARDED}: {e}"))?;
    let mut map = None;
    let mut total = None;
    for (k, v) in entries {
        match k.as_str() {
            "weight_map" => {
                let Json::Object(obj) = v else {
                    return Err(format!("{SHARDED}: `weight_map` is not an object"));
                };
                // `serde_json::Value` collapses duplicate keys, so check the raw object text.
                if let Some(raw) = weight_map_object(text) {
                    unique_object(raw, "weight_map").map_err(|e| format!("{SHARDED}: {e}"))?;
                }
                map = Some(obj.into_iter().collect());
            }
            "metadata" => {
                if let Some(n) = v.get("total_size").and_then(Json::as_u64) {
                    total = Some(n);
                }
            }
            _ => {}
        }
    }
    let map = map.ok_or_else(|| format!("{SHARDED}: index has no `weight_map`"))?;
    Ok((map, total))
}

/// Load a sharded Hugging Face model directory using `model.safetensors.index.json`.
pub(crate) fn load_sharded(dir: &str) -> Result<BTreeMap<String, Arc<TensorVal>>, String> {
    let index_path = Path::new(dir).join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&index_path)
        .map_err(|e| format!("{SHARDED}: cannot read {}: {e}", index_path.display()))?;
    let (entries, total_size) = index_entries(&text)?;
    let mut shards: BTreeMap<String, Shard> = BTreeMap::new();
    let mut out: BTreeMap<String, Arc<TensorVal>> = BTreeMap::new();

    for (key, value) in entries {
        let (shard_name, alias) = match value {
            Json::String(s) => (s, None),
            Json::Object(obj) => {
                let alias = parse_alias(&key, &Json::Object(obj.clone()), SHARDED)?;
                (alias.location.clone(), Some(alias))
            }
            _ => {
                return Err(format!(
                    "{SHARDED}: weight_map entry `{key}` is neither a shard name nor an alias"
                ));
            }
        };
        safe_shard_path(&shard_name)?;
        if !shards.contains_key(&shard_name) {
            let path = Path::new(dir).join(&shard_name);
            if !path.exists() {
                return Err(format!(
                    "{SHARDED}: weight_map entry `{key}` points to missing shard `{shard_name}`"
                ));
            }
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("{SHARDED}: cannot read `{shard_name}`: {e}"))?;
            let shard = parse_shard_bytes(&bytes, SHARDED)?;
            shards.insert(shard_name.clone(), shard);
        }
        let shard = shards.get(&shard_name).expect("shard was just loaded");
        if out.contains_key(&key) {
            return Err(format!("{SHARDED}: duplicate weight_map key `{key}`"));
        }
        let tensor = match alias {
            Some(a) => {
                if let Some(target) = &a.target
                    && let Some(t) = shard.tensors.get(target)
                {
                    Arc::clone(t)
                } else {
                    resolve_alias(&key, &a, shard, SHARDED)?
                }
            }
            None => {
                if let Some(t) = shard.tensors.get(&key) {
                    Arc::clone(t)
                } else {
                    let resolved = shard
                        .aliases
                        .iter()
                        .find(|(n, _)| *n == key)
                        .map(|(_, a)| resolve_alias(&key, a, shard, SHARDED))
                        .transpose()?;
                    match resolved {
                        Some(t) => t,
                        None => {
                            return Err(format!(
                                "{SHARDED}: weight_map entry `{key}` is missing from shard `{shard_name}`"
                            ));
                        }
                    }
                }
            }
        };
        out.insert(key, tensor);
    }

    // A shard header may also declare an alias pointing into another already-loaded shard.
    for (shard_name, shard) in &shards {
        for (name, alias) in &shard.aliases {
            if out.contains_key(name) {
                continue;
            }
            if let Some(other) = shards.get(&alias.location) {
                let t = resolve_alias(name, alias, other, SHARDED)?;
                out.insert(name.clone(), t);
            }
        }
        let _ = shard_name;
    }

    if let Some(want) = total_size {
        let got: u64 = out
            .values()
            .map(|t| {
                (t.len() as u64)
                    * match dtype_of(t) {
                        HfDtype::F16 | HfDtype::BF16 => 2,
                        HfDtype::F32 | HfDtype::I32 => 4,
                        HfDtype::F64 | HfDtype::I64 => 8,
                        HfDtype::Bool => 1,
                    }
            })
            .sum();
        if want != got {
            return Err(format!(
                "{SHARDED}: total_size {want} does not match loaded tensors {got}"
            ));
        }
    }
    Ok(out)
}

/// The map of tensors as a Telvax `Map[Text, Tensor]` value.
pub(crate) fn tensor_map_value(tensors: &BTreeMap<String, Arc<TensorVal>>) -> Value {
    Value::map(
        tensors
            .iter()
            .map(|(k, t)| {
                (
                    MapKey::Str(Arc::from(k.as_str())),
                    Value::Tensor(Arc::clone(t)),
                )
            })
            .collect(),
    )
}

/// Serializes one `TensorVal` to little-endian bytes with its HF `dtype` and `shape`.
pub fn tensor_bytes(t: &TensorVal) -> Result<(String, Vec<usize>, Vec<u8>), String> {
    use crate::value::HalfKind;
    use arrow::array::{
        BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array, UInt8Array,
        UInt16Array,
    };
    let mut data: Vec<u8> = Vec::new();
    let dtype = if let Some(h) = t.half {
        let arr = t
            .array
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| "half tensor does not have a UInt16 buffer".to_string())?;
        for v in arr.values() {
            data.extend_from_slice(&v.to_le_bytes());
        }
        match h {
            HalfKind::BF16 => "BF16",
            HalfKind::F16 => "F16",
        }
    } else {
        match t.dtype() {
            &arrow::datatypes::DataType::Float32 => {
                let a = t.array.as_any().downcast_ref::<Float32Array>().unwrap();
                for v in a.values() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                "F32"
            }
            &arrow::datatypes::DataType::Float64 => {
                let a = t.array.as_any().downcast_ref::<Float64Array>().unwrap();
                for v in a.values() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                "F64"
            }
            &arrow::datatypes::DataType::Int64 => {
                let a = t.array.as_any().downcast_ref::<Int64Array>().unwrap();
                for v in a.values() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                "I64"
            }
            &arrow::datatypes::DataType::Int32 => {
                let a = t.array.as_any().downcast_ref::<Int32Array>().unwrap();
                for v in a.values() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                "I32"
            }
            &arrow::datatypes::DataType::Int16 => {
                let a = t.array.as_any().downcast_ref::<Int16Array>().unwrap();
                for v in a.values() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                "I32"
            }
            &arrow::datatypes::DataType::UInt16 => {
                let a = t.array.as_any().downcast_ref::<UInt16Array>().unwrap();
                for v in a.values() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                "F16"
            }
            &arrow::datatypes::DataType::UInt8 => {
                let a = t.array.as_any().downcast_ref::<UInt8Array>().unwrap();
                data.extend_from_slice(a.values());
                "U8"
            }
            &arrow::datatypes::DataType::Boolean => {
                let a = t.array.as_any().downcast_ref::<BooleanArray>().unwrap();
                for i in 0..a.len() {
                    data.push(u8::from(a.value(i)));
                }
                "BOOL"
            }
            other => return Err(format!("unsupported safetensors tensor dtype {other}")),
        }
    };
    Ok((dtype.to_string(), t.shape.clone(), data))
}

/// Writes a standard Hugging Face safetensors file (sorted keys, 8-byte header length, padded
/// JSON header, raw little-endian tensor data) and fsyncs it.
pub fn write_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, Arc<TensorVal>>,
) -> Result<(), String> {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, t) in tensors {
        let (dtype, shape, bytes) = tensor_bytes(t)?;
        let begin = body.len();
        body.extend_from_slice(&bytes);
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String(dtype));
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|d| serde_json::Value::from(*d as u64))
                    .collect(),
            ),
        );
        entry.insert(
            "data_offsets".into(),
            serde_json::json!([begin, body.len()]),
        );
        header.insert(name.clone(), serde_json::Value::Object(entry));
    }
    let mut head = serde_json::Value::Object(header).to_string().into_bytes();
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let mut file = std::fs::File::create(path)
        .map_err(|e| format!("cannot create `{}`: {e}", path.display()))?;
    file.write_all(&(head.len() as u64).to_le_bytes())
        .and_then(|_| file.write_all(&head))
        .and_then(|_| file.write_all(&body))
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
    Ok(())
}
