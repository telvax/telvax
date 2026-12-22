//! Blockwise NF4 quantization and QLoRA quantized matmul (RFC 0053, #628).
//!
//! The codebook, block-64 absmax, affine uint8 double quantization and low-nibble-first packing
//! follow the canonical bitsandbytes-compatible layout pinned by RFC 0053 §2. All arithmetic is
//! `f32`; dequantized weights are rounded to the compute dtype (`bf16` or `f16`, round-to-nearest-even)
//! and `quantized_matmul` uses the RFC 0048/0050 pairwise-128 accumulation contract.

use std::sync::Arc;

use crate::RuntimeError;
use crate::accum::pairwise_dot_strided;
use crate::value::{TensorVal, Value};

const QUANT: &str = "std.quantization.quantize_nf4";
const MATMUL: &str = "std.quantization.quantized_matmul";

/// The canonical 16-entry NF4 codebook (bitsandbytes / QLoRA).
pub const NF4_CODEBOOK: [f32; 16] = [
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

/// Affine uint8 double quantization of a block's `f32` absmax vector (RFC 0053 §2).
#[derive(Debug, Clone)]
pub struct DoubleQuant {
    pub quant_absmax: Vec<u8>,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub group_size: usize,
}

impl DoubleQuant {
    /// Dequantizes the stored absmax values with `min + q * (max - min) / 255`.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.quant_absmax.len());
        for (i, &q) in self.quant_absmax.iter().enumerate() {
            let g = i / self.group_size;
            let lo = self.min[g];
            let range = self.max[g] - lo;
            let range = if range == 0.0 { 1.0 } else { range };
            out.push(lo + f32::from(q) * range / 255.0);
        }
        out
    }
}

/// A blockwise NF4 quantized weight matrix of shape `[Out, In]`.
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    /// Packed 4-bit codes, two per byte, low nibble first.
    pub codes: Vec<u8>,
    /// Effective absmax per block (after double quantization when enabled).
    pub absmax: Vec<f32>,
    pub double_quant: Option<DoubleQuant>,
    pub shape: Vec<usize>,
    pub compute_dtype: String,
    pub block_size: usize,
}

fn err<T>(msg: impl Into<String>) -> Result<T, RuntimeError> {
    Err(RuntimeError::new(msg))
}

/// Nearest NF4 code, ties to the lower index.
pub fn nearest_nf4(u: f32) -> (u8, f32) {
    let mut best = 0u8;
    let mut best_err = (u - NF4_CODEBOOK[0]).abs();
    for i in 1..16 {
        let e = (u - NF4_CODEBOOK[i]).abs();
        if e < best_err {
            best_err = e;
            best = i as u8;
        }
    }
    (best, NF4_CODEBOOK[best as usize])
}

/// Round a single-precision value to a compute dtype with round-to-nearest-even.
pub fn round_compute(x: f32, compute_dtype: &str) -> f32 {
    match compute_dtype {
        "bf16" => half::bf16::from_f32(x).to_f32(),
        "f16" => half::f16::from_f32(x).to_f32(),
        _ => x,
    }
}

impl QuantizedTensor {
    /// Number of flattened weight elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Unpacks the low-nibble-first codes into one `u8` code per element.
    pub fn unpack_codes(&self) -> Vec<u8> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let byte = self.codes[i / 2];
            out.push(if i % 2 == 0 { byte & 0x0f } else { byte >> 4 });
        }
        out
    }

    /// Dequantizes to an Arrow tensor in `compute_dtype` (`bf16` or `f16`).
    pub fn dequantize(&self) -> TensorVal {
        let codes = self.unpack_codes();
        let mut out = Vec::with_capacity(codes.len());
        for (i, &c) in codes.iter().enumerate() {
            let block = i / self.block_size;
            let absmax = self.absmax.get(block).copied().unwrap_or(1e-12);
            out.push(round_compute(
                absmax * NF4_CODEBOOK[c as usize],
                &self.compute_dtype,
            ));
        }
        match self.compute_dtype.as_str() {
            "f16" => TensorVal::from_f16(self.shape.clone(), out),
            _ => TensorVal::from_bf16(self.shape.clone(), out),
        }
    }

    /// Dequantized `f32` values, used by `quantized_matmul` and the training forward.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let codes = self.unpack_codes();
        let mut out = Vec::with_capacity(codes.len());
        for (i, &c) in codes.iter().enumerate() {
            let block = i / self.block_size;
            let absmax = self.absmax.get(block).copied().unwrap_or(1e-12);
            out.push(absmax * NF4_CODEBOOK[c as usize]);
        }
        out
    }
}

/// `std.quantization.quantize_nf4(w, compute_dtype?, block_size?, double_quant?)`.
pub fn quantize_nf4(
    w: &TensorVal,
    compute_dtype: &str,
    block_size: usize,
    double_quant: bool,
) -> Result<QuantizedTensor, String> {
    if compute_dtype != "bf16" && compute_dtype != "f16" {
        return Err(format!(
            "{QUANT}: compute_dtype must be `bf16` or `f16`, found `{compute_dtype}`"
        ));
    }
    if block_size == 0 {
        return Err(format!("{QUANT}: block_size must be positive, found 0"));
    }
    let n: usize = w.shape.iter().product();
    if n % block_size != 0 {
        return Err(format!(
            "{QUANT}: block_size must be positive and divide the flattened length {n}"
        ));
    }
    let xs = w.to_f32_vec();
    if xs.len() != n {
        return Err(format!(
            "{QUANT}: tensor has {} elements, shape {:?} needs {n}",
            xs.len(),
            w.shape
        ));
    }
    let nblocks = n / block_size;
    let mut codes = vec![0u8; n / 2];
    let mut absmax = Vec::with_capacity(nblocks);
    for (b, block) in xs.chunks_exact(block_size).enumerate() {
        let am = block.iter().map(|x| x.abs()).fold(1e-12_f32, f32::max);
        absmax.push(am);
        for (j, &x) in block.iter().enumerate() {
            let u = (x / am).clamp(-1.0, 1.0);
            let (code, _) = nearest_nf4(u);
            let i = b * block_size + j;
            if i % 2 == 0 {
                codes[i / 2] |= code;
            } else {
                codes[i / 2] |= code << 4;
            }
        }
    }
    let dq = if double_quant {
        let group_size = 64;
        let mut quant_absmax = Vec::with_capacity(nblocks);
        let mut min = Vec::new();
        let mut max = Vec::new();
        for g in absmax.chunks(group_size) {
            let lo = g.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let range = if hi == lo { 1.0 } else { hi - lo };
            min.push(lo);
            max.push(hi);
            for &a in g {
                let q = ((a - lo) / (range / 255.0)).round().clamp(0.0, 255.0) as u8;
                quant_absmax.push(q);
            }
        }
        let dq = DoubleQuant {
            quant_absmax,
            min,
            max,
            group_size,
        };
        absmax = dq.dequantize();
        Some(dq)
    } else {
        None
    };
    Ok(QuantizedTensor {
        codes,
        absmax,
        double_quant: dq,
        shape: w.shape.clone(),
        compute_dtype: compute_dtype.to_string(),
        block_size,
    })
}

/// `std.quantization.dequantize_nf4(q) -> Tensor[bf16|f16, ...]`.
pub fn dequantize_nf4(q: &QuantizedTensor) -> TensorVal {
    q.dequantize()
}

/// `std.quantization.quantized_matmul(q, x)`: `x @ dequantize_nf4(q)^T` in `f32` accumulation.
pub fn quantized_matmul(q: &QuantizedTensor, x: &TensorVal) -> Result<TensorVal, RuntimeError> {
    let w = q.dequantize_f32();
    let (out_dim, in_dim) = match q.shape.as_slice() {
        [o, i] => (*o, *i),
        other => {
            return err(format!(
                "{MATMUL}: quantized weight must be rank 2, found {other:?}"
            ));
        }
    };
    if x.shape.len() < 2 {
        return err(format!(
            "{MATMUL}: x must have rank >= 2, found {:?}",
            x.shape
        ));
    }
    let k = *x.shape.last().unwrap();
    if k != in_dim {
        return err(format!(
            "{MATMUL}: inner dimensions {} and {} do not match",
            k, in_dim
        ));
    }
    let xs = x.to_f32_vec();
    let batch: usize = x.shape[..x.shape.len() - 1].iter().product();
    let mut out = Vec::with_capacity(batch * out_dim);
    for r in 0..batch {
        for j in 0..out_dim {
            out.push(pairwise_dot_strided(
                &xs,
                r * in_dim,
                1,
                &w,
                j * in_dim,
                1,
                in_dim,
            ));
        }
    }
    let mut shape = x.shape[..x.shape.len() - 1].to_vec();
    shape.push(out_dim);
    Ok(TensorVal::from_f32(shape, out))
}

/// Runtime entry point for `std.quantization.quantized_matmul`.
pub(crate) fn quantized_matmul_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if args.len() != 2 {
        return err(format!(
            "{MATMUL}: expected 2 arguments, found {}",
            args.len()
        ));
    }
    let Value::Native(Native::QuantizedTensor(q)) = &args[0] else {
        return err(format!(
            "{MATMUL}: first argument must be a QuantizedTensor, found {}",
            args[0].type_name()
        ));
    };
    let Value::Tensor(x) = &args[1] else {
        return err(format!(
            "{MATMUL}: second argument must be a Tensor, found {}",
            args[1].type_name()
        ));
    };
    quantized_matmul(q, x).map(|t| Value::Tensor(Arc::new(t)))
}

use crate::value::Native;

/// Runtime `std.quantization.quantize_nf4(w, compute_dtype?, block_size?, double_quant?)`.
pub(crate) fn quantize_nf4_value(args: &[Value]) -> Result<Value, RuntimeError> {
    if !(1..=4).contains(&args.len()) {
        return err(format!(
            "{QUANT}: expected 1 to 4 arguments, found {}",
            args.len()
        ));
    }
    let Value::Tensor(w) = &args[0] else {
        return err(format!("{QUANT}: argument 1 must be a Tensor"));
    };
    let dtype = match args.get(1) {
        None => "bf16".to_string(),
        Some(Value::Str(s)) => s.to_string(),
        _ => return err(format!("{QUANT}: compute_dtype must be Text")),
    };
    let block = match args.get(2) {
        None => 64,
        Some(Value::Int(n)) if *n > 0 => *n as usize,
        _ => return err(format!("{QUANT}: block_size must be a positive Int")),
    };
    let dq = match args.get(3) {
        None => true,
        Some(Value::Bool(b)) => *b,
        _ => return err(format!("{QUANT}: double_quant must be a Bool")),
    };
    Ok(match quantize_nf4(w, &dtype, block, dq) {
        Ok(q) => Value::Ok(Box::new(Value::Native(Native::QuantizedTensor(Arc::new(
            q,
        ))))),
        Err(e) => Value::Err(Box::new(Value::str(e))),
    })
}

/// Runtime `std.quantization.dequantize_nf4(q)`.
pub(crate) fn dequantize_nf4_value(args: &[Value]) -> Result<Value, RuntimeError> {
    let Value::Native(Native::QuantizedTensor(q)) = args
        .first()
        .ok_or_else(|| RuntimeError::new(format!("{QUANT}: missing argument")))?
    else {
        return err(format!(
            "std.quantization.dequantize_nf4: expected QuantizedTensor"
        ));
    };
    Ok(Value::Tensor(Arc::new(q.dequantize())))
}

/// Methods of `QuantizedTensor`: `dequantize`, `shape`, `compute_dtype`, `block_size`, `mean_abs_error`.
pub(crate) fn method(
    q: &QuantizedTensor,
    name: &str,
    args: &[Value],
) -> Result<Value, RuntimeError> {
    if !args.is_empty() {
        return err(format!("QuantizedTensor.{name} takes no arguments"));
    }
    Ok(match name {
        "dequantize" => Value::Tensor(Arc::new(q.dequantize())),
        "shape" => Value::vec(q.shape.iter().map(|d| Value::Int(*d as i64)).collect()),
        "compute_dtype" => Value::str(q.compute_dtype.as_str()),
        "block_size" => Value::Int(q.block_size as i64),
        "double_quant" => Value::Bool(q.double_quant.is_some()),
        other => return err(format!("QuantizedTensor has no method `{other}`")),
    })
}
