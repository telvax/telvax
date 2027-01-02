//! Supervised fine-tuning datasets: JSONL / Parquet readers, prompt-token `-100` masking,
//! deterministic shuffling and right-padded batches (RFC 0053 §3).

use std::sync::Arc;

#[allow(unused_imports)]
use arrow::array::{Array, Int64Array, StringArray};
use arrow::datatypes::DataType;
use serde_json::Value as Json;

use crate::RuntimeError;
use crate::accum::pairwise_sum_by;
use crate::value::{MapKey, Native, TensorVal, Value};

const DATA: &str = "std.data";

#[derive(Debug, Clone)]
pub struct SftRecord {
    pub prompt: String,
    pub completion: String,
}

#[derive(Debug, Clone, Default)]
pub struct Dataset {
    pub records: Vec<SftRecord>,
}

#[derive(Debug, Clone)]
pub struct EncodedSample {
    pub input_ids: Vec<i64>,
    pub labels: Vec<i64>,
}

#[derive(Debug, Clone)]
pub struct EncodedDataset {
    pub samples: Vec<EncodedSample>,
    pub eos_token_id: i64,
    pub pad_token_id: i64,
}

#[derive(Debug, Clone)]
pub struct Batch {
    pub input_ids: TensorVal,
    pub labels: TensorVal,
    /// `true` for real tokens, `false` for padding (RFC 0053 §3).
    pub attention_mask: TensorVal,
}

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

impl EncodedDataset {
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.samples.len()
    }
}

impl Batch {
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.input_ids.shape.first().copied().unwrap_or(0)
    }

    pub fn seq_len(&self) -> usize {
        self.input_ids.shape.get(1).copied().unwrap_or(0)
    }
}

fn parse_record(line: &str, index: usize, path: &str) -> Result<SftRecord, String> {
    let j: Json = serde_json::from_str(line).map_err(|e| {
        format!(
            "{DATA}.load_jsonl: invalid JSON on line {} of `{path}`: {e}",
            index + 1
        )
    })?;
    let Json::Object(obj) = &j else {
        return Err(format!(
            "{DATA}.load_jsonl: line {} of `{path}` is not a JSON object",
            index + 1
        ));
    };
    let field = |key: &str| -> Result<String, String> {
        match obj.get(key) {
            Some(Json::String(s)) => Ok(s.clone()),
            _ => Err(format!(
                "{DATA}.encode_sft: record {index} is missing `{key}`"
            )),
        }
    };
    Ok(SftRecord {
        prompt: field("prompt")?,
        completion: field("completion")?,
    })
}

/// `std.data.load_jsonl(path)`: one `{"prompt": Text, "completion": Text}` object per line.
pub fn load_jsonl(path: &str) -> Result<Dataset, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{DATA}.load_jsonl: cannot read `{path}`: {e}"))?;
    let mut records = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        records.push(parse_record(line, records.len(), path)?);
    }
    Ok(Dataset { records })
}

/// `std.data.load_parquet(path, prompt_col, completion_col)`.
#[cfg(feature = "tables")]
pub fn load_parquet(path: &str, prompt_col: &str, completion_col: &str) -> Result<Dataset, String> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = std::fs::File::open(path)
        .map_err(|e| format!("{DATA}.load_parquet: cannot read `{path}`: {e}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("{DATA}.load_parquet: invalid Parquet file `{path}`: {e}"))?;
    let reader = builder
        .build()
        .map_err(|e| format!("{DATA}.load_parquet: invalid Parquet file `{path}`: {e}"))?;
    let col =
        |batch: &arrow::record_batch::RecordBatch, name: &str| -> Result<Vec<String>, String> {
            let arr = batch.column_by_name(name).ok_or_else(|| {
                format!("{DATA}.load_parquet: column `{name}` not found in `{path}`")
            })?;
            let s = arr.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
                format!("{DATA}.load_parquet: column `{name}` must be a string column")
            })?;
            Ok((0..s.len())
                .map(|i| {
                    if s.is_null(i) {
                        String::new()
                    } else {
                        s.value(i).to_string()
                    }
                })
                .collect())
        };
    let mut records = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|e| format!("{DATA}.load_parquet: cannot read `{path}`: {e}"))?;
        let prompts = col(&batch, prompt_col)?;
        let completions = col(&batch, completion_col)?;
        if prompts.len() != completions.len() {
            return Err(format!("{DATA}.load_parquet: column length mismatch"));
        }
        for (prompt, completion) in prompts.into_iter().zip(completions) {
            let i = records.len();
            if prompt.is_empty() {
                return Err(format!("{DATA}.encode_sft: record {i} is missing `prompt`"));
            }
            if completion.is_empty() {
                return Err(format!(
                    "{DATA}.encode_sft: record {i} is missing `completion`"
                ));
            }
            records.push(SftRecord { prompt, completion });
        }
    }
    Ok(Dataset { records })
}

#[cfg(not(feature = "tables"))]
pub fn load_parquet(
    _path: &str,
    _prompt_col: &str,
    _completion_col: &str,
) -> Result<Dataset, String> {
    Err(format!(
        "{DATA}.load_parquet: requires the `tables` build of Telvax"
    ))
}

/// `std.data.encode_sft(dataset, tokenizer, max_seq_len, add_eos?)`.
#[cfg(any(feature = "onnx", feature = "onnx-dynamic"))]
pub fn encode_sft(
    dataset: &Dataset,
    tokenizer: &crate::onnx::TokenizerVal,
    max_seq_len: usize,
    add_eos: bool,
) -> Result<EncodedDataset, String> {
    if max_seq_len == 0 {
        return Err(format!(
            "{DATA}.encode_sft: max_seq_len must be positive, found 0"
        ));
    }
    let eos_token_id = tokenizer
        .0
        .token_to_id("<|endoftext|>")
        .map(i64::from)
        .unwrap_or(2);
    let pad_token_id = tokenizer
        .0
        .token_to_id("<|pad|>")
        .map(i64::from)
        .unwrap_or(eos_token_id);
    let mut samples = Vec::with_capacity(dataset.records.len());
    for (i, rec) in dataset.records.iter().enumerate() {
        let p = tokenizer
            .0
            .encode(&*rec.prompt, false)
            .map_err(|e| format!("{DATA}.encode_sft: cannot encode prompt of record {i}: {e}"))?;
        let c = tokenizer.0.encode(&*rec.completion, false).map_err(|e| {
            format!("{DATA}.encode_sft: cannot encode completion of record {i}: {e}")
        })?;
        let mut input_ids: Vec<i64> = p.get_ids().iter().map(|&x| i64::from(x)).collect();
        let mut labels: Vec<i64> = vec![-100; input_ids.len()];
        let comp: Vec<i64> = c.get_ids().iter().map(|&x| i64::from(x)).collect();
        input_ids.extend_from_slice(&comp);
        labels.extend_from_slice(&comp);
        if add_eos {
            input_ids.push(eos_token_id);
            labels.push(eos_token_id);
        }
        input_ids.truncate(max_seq_len);
        labels.truncate(max_seq_len);
        if !labels.iter().any(|&x| x != -100) {
            return Err(format!(
                "{DATA}.encode_sft: sample {i} has no completion tokens after truncation at max_seq_len {max_seq_len}"
            ));
        }
        samples.push(EncodedSample { input_ids, labels });
    }
    Ok(EncodedDataset {
        samples,
        eos_token_id,
        pad_token_id,
    })
}

#[cfg(not(any(feature = "onnx", feature = "onnx-dynamic")))]
pub fn encode_sft(
    _dataset: &Dataset,
    _tokenizer: &crate::onnx::TokenizerVal,
    _max_seq_len: usize,
    _add_eos: bool,
) -> Result<EncodedDataset, String> {
    Err(format!(
        "{DATA}.encode_sft: requires the `onnx-dynamic` build of Telvax"
    ))
}

/// `std.data.batches(encoded, batch_size, pad_token_id, shuffle?, seed?)`.
pub fn batches(
    encoded: &EncodedDataset,
    batch_size: usize,
    pad_token_id: i64,
    shuffle: bool,
    seed: i64,
) -> Result<Vec<Batch>, String> {
    if batch_size == 0 {
        return Err(format!(
            "{DATA}.batches: batch_size must be positive, found 0"
        ));
    }
    let mut order: Vec<usize> = (0..encoded.samples.len()).collect();
    if shuffle {
        let rng = crate::value::GeneratorVal::new(seed);
        for i in (1..order.len()).rev() {
            let j = rng.below((i + 1) as u64) as usize;
            order.swap(i, j);
        }
    }
    let mut out = Vec::new();
    for chunk in order.chunks(batch_size) {
        let width = chunk
            .iter()
            .map(|&i| encoded.samples[i].input_ids.len())
            .max()
            .unwrap_or(0);
        let b = chunk.len();
        let mut ids = vec![pad_token_id; b * width];
        let mut labels = vec![-100_i64; b * width];
        let mut am = vec![false; b * width];
        for (row, &idx) in chunk.iter().enumerate() {
            let s = &encoded.samples[idx];
            let n = s.input_ids.len();
            ids[row * width..row * width + n].copy_from_slice(&s.input_ids);
            labels[row * width..row * width + n].copy_from_slice(&s.labels);
            am[row * width..row * width + n].fill(true);
        }
        out.push(Batch {
            input_ids: TensorVal::from_i64(vec![b, width], ids),
            labels: TensorVal::from_i64(vec![b, width], labels),
            attention_mask: TensorVal::from_bool(vec![b, width], am),
        });
    }
    Ok(out)
}

/// Shifted cross-entropy with `-100` ignore index, returning `(mean_nll, dlogits)` where
/// `logits` has shape `[B, T, V]` and `labels` `[B, T]`.
pub fn masked_shifted_ce(
    logits: &[f32],
    labels: &[i64],
    b: usize,
    t: usize,
    v: usize,
) -> (f64, Vec<f32>) {
    let mut dlogits = vec![0.0_f32; b * t * v];
    let count = (0..b)
        .flat_map(|bi| (0..t.saturating_sub(1)).map(move |ti| labels[bi * t + ti + 1]))
        .filter(|&x| x >= 0)
        .count();
    if count == 0 {
        return (f64::INFINITY, dlogits);
    }
    let mut total = 0.0_f64;
    for bi in 0..b {
        for ti in 0..t.saturating_sub(1) {
            let label = labels[bi * t + ti + 1];
            if label < 0 {
                continue;
            }
            let pos = bi * t + ti;
            let row = &logits[pos * v..(pos + 1) * v];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
            let sum = pairwise_sum_by(v, |j| f64::from(ex[j]));
            let inv = (1.0 / sum) as f32;
            let probs: Vec<f32> = ex.iter().map(|x| *x * inv).collect();
            total -= (probs[label as usize].max(1e-12) as f64).ln();
            for j in 0..v {
                dlogits[pos * v + j] =
                    (probs[j] - if j == label as usize { 1.0 } else { 0.0 }) / count as f32;
            }
        }
    }
    (total / count as f64, dlogits)
}

/// Mean NLL over labels != -100, with shifted logits (for `std.eval.perplexity`).
pub fn masked_nll(
    logits: &[f32],
    labels: &[i64],
    b: usize,
    t: usize,
    v: usize,
) -> Result<f64, String> {
    let mut total = 0.0_f64;
    let mut count = 0usize;
    for bi in 0..b {
        for ti in 0..t.saturating_sub(1) {
            let label = labels[bi * t + ti + 1];
            if label < 0 {
                continue;
            }
            if label as usize >= v {
                return Err(format!("{DATA}: label {label} is outside vocab_size {v}"));
            }
            let pos = bi * t + ti;
            let row = &logits[pos * v..(pos + 1) * v];
            if row.iter().any(|x| !x.is_finite()) {
                return Err(format!(
                    "std.eval.perplexity: non-finite logits in batch {bi}"
                ));
            }
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
            let sum = pairwise_sum_by(v, |j| f64::from(ex[j]));
            let p = (ex[label as usize] as f64 / sum).max(1e-12);
            total -= p.ln();
            count += 1;
        }
    }
    Ok(total / count.max(1) as f64)
}

pub(crate) fn method(dataset: &Dataset, name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("Dataset.{name} takes no arguments"));
    }
    match name {
        "len" => Ok(Value::Int(dataset.len() as i64)),
        "records" => Ok(Value::vec(
            dataset
                .records
                .iter()
                .map(|r| {
                    Value::map(vec![
                        (MapKey::Str("prompt".into()), Value::str(r.prompt.as_str())),
                        (
                            MapKey::Str("completion".into()),
                            Value::str(r.completion.as_str()),
                        ),
                    ])
                })
                .collect(),
        )),
        other => err(format!("Dataset has no method `{other}`")),
    }
}

pub(crate) fn encoded_method(
    enc: &EncodedDataset,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("EncodedDataset.{name} takes no arguments"));
    }
    match name {
        "len" => Ok(Value::Int(enc.len() as i64)),
        "samples" => Ok(Value::vec(
            enc.samples
                .iter()
                .map(|s| {
                    Value::map(vec![
                        (
                            MapKey::Str("input_ids".into()),
                            Value::vec(s.input_ids.iter().map(|&x| Value::Int(x)).collect()),
                        ),
                        (
                            MapKey::Str("labels".into()),
                            Value::vec(s.labels.iter().map(|&x| Value::Int(x)).collect()),
                        ),
                    ])
                })
                .collect(),
        )),
        "eos_token_id" => Ok(Value::Int(enc.eos_token_id)),
        "pad_token_id" => Ok(Value::Int(enc.pad_token_id)),
        other => err(format!("EncodedDataset has no method `{other}`")),
    }
}

pub(crate) fn batch_method(
    batch: &Batch,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("Batch.{name} takes no arguments"));
    }
    match name {
        "input_ids" => Ok(Value::Tensor(Arc::new(batch.input_ids.clone()))),
        "labels" => Ok(Value::Tensor(Arc::new(batch.labels.clone()))),
        "attention_mask" => Ok(Value::Tensor(Arc::new(batch.attention_mask.clone()))),
        other => err(format!("Batch has no method `{other}`")),
    }
}

pub(crate) fn tensor_i64(t: &TensorVal) -> Result<Vec<i64>, RuntimeError> {
    if t.dtype() != &DataType::Int64 {
        return err(format!("expected an i64 tensor, found {:?}", t.dtype()));
    }
    Ok(t.array
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("i64 array")
        .values()
        .to_vec())
}

fn optional_i64(v: Option<&Value>, default: i64, what: &str) -> Result<i64, RuntimeError> {
    match v {
        None => Ok(default),
        Some(Value::Int(i)) => Ok(*i),
        _ => err(format!("{DATA}: {what} must be an Int")),
    }
}

/// Runtime `std.data.load_jsonl(path) -> Result[Dataset, Text]`.
pub(crate) fn load_jsonl_value(args: &[Value]) -> Result<Value, RuntimeError> {
    let path = crate::std_impl::want_str(
        args.first()
            .ok_or_else(|| RuntimeError::new(format!("{DATA}.load_jsonl: missing path")))?,
    )?;
    Ok(match load_jsonl(&path) {
        Ok(d) => Value::Ok(Box::new(Value::Native(Native::Dataset(Arc::new(d))))),
        Err(e) => Value::Err(Box::new(Value::str(e))),
    })
}

/// Runtime `std.data.load_parquet(path, prompt_col, completion_col) -> Result[Dataset, Text]`.
pub(crate) fn load_parquet_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 3 {
        return err(format!("{DATA}.load_parquet: expected 3 arguments"));
    }
    let path = crate::std_impl::want_str(&args[0])?;
    let pcol = crate::std_impl::want_str(&args[1])?;
    let ccol = crate::std_impl::want_str(&args[2])?;
    Ok(match load_parquet(&path, &pcol, &ccol) {
        Ok(d) => Value::Ok(Box::new(Value::Native(Native::Dataset(Arc::new(d))))),
        Err(e) => Value::Err(Box::new(Value::str(e))),
    })
}

/// Runtime `std.data.encode_sft(dataset, tokenizer, max_seq_len, add_eos?) -> Result[EncodedDataset, Text]`.
pub(crate) fn encode_sft_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(3..=4).contains(&args.len()) {
        return err(format!("{DATA}.encode_sft: expected 3 to 4 arguments"));
    }
    let Value::Native(Native::Dataset(d)) = &args[0] else {
        return err(format!("{DATA}.encode_sft: expected Dataset"));
    };
    let Value::Native(Native::Tokenizer(tok)) = &args[1] else {
        return err(format!("{DATA}.encode_sft: expected Tokenizer"));
    };
    let max_len = optional_i64(args.get(2), 0, "max_seq_len")?;
    let add_eos = match args.get(3) {
        None => true,
        Some(Value::Bool(b)) => *b,
        _ => return err(format!("{DATA}.encode_sft: add_eos must be a Bool")),
    };
    Ok(match encode_sft(d, tok, max_len.max(0) as usize, add_eos) {
        Ok(e) => Value::Ok(Box::new(Value::Native(Native::EncodedDataset(Arc::new(e))))),
        Err(e) => Value::Err(Box::new(Value::str(e))),
    })
}

/// Runtime `std.data.batches(encoded, batch_size, pad_token_id, shuffle?, seed?) -> Result[List[Batch], Text]`.
pub(crate) fn batches_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(3..=5).contains(&args.len()) {
        return err(format!("{DATA}.batches: expected 3 to 5 arguments"));
    }
    let Value::Native(Native::EncodedDataset(e)) = &args[0] else {
        return err(format!("{DATA}.batches: expected EncodedDataset"));
    };
    let bs = optional_i64(args.get(1), 0, "batch_size")?;
    let pad = optional_i64(args.get(2), 0, "pad_token_id")?;
    let shuffle = match args.get(3) {
        None => false,
        Some(Value::Bool(b)) => *b,
        _ => return err(format!("{DATA}.batches: shuffle must be a Bool")),
    };
    let seed = optional_i64(args.get(4), 0, "seed")?;
    Ok(match batches(e, bs.max(0) as usize, pad, shuffle, seed) {
        Ok(v) => Value::Ok(Box::new(Value::vec(
            v.into_iter()
                .map(|b| Value::Native(Native::Batch(Arc::new(b))))
                .collect(),
        ))),
        Err(e) => Value::Err(Box::new(Value::str(e))),
    })
}
