//! PTX module cache and kernel launcher over the CUDA Driver API (RFC 0049 sections 3-4).
//!
//! `cuModuleLoadDataEx` compiles the embedded PTX emitted by `compiler/accel/src/ptx.rs` with
//! `CU_JIT_TARGET omitted (JIT inherits the current context target)`, `CU_JIT_OPTIMIZATION_LEVEL = 3`, `CU_JIT_FMA = 0` and a
//! 4 KiB `CU_JIT_ERROR_LOG_BUFFER`. Modules are cached per `(device_ordinal, sm, hash(ptx), mode)`.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_uint, c_void};

use super::MatmulMode;
use super::context::CudaContext;
use super::driver::{
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_FMA,
    CU_JIT_OPTIMIZATION_LEVEL, CUDA_SUCCESS, CUfunction, CUmodule, CudaError,
    JIT_ERROR_LOG_BYTES, MIN_SM,
};

/// PTX emitted by `compiler/accel/src/ptx.rs` (`sm_80`, LLVM 22 NVPTX).
pub const EMBEDDED_PTX: &str = include_str!("kernels.sm_80.ptx");

/// Parameter kinds in `kernelParams` declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// `ptr addrspace(1)` / `CUdeviceptr`, passed as `u64`.
    U64,
    /// `i32`, passed as `i32`.
    I32,
    /// `float`, passed as `f32`.
    F32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelSignature {
    pub name: &'static str,
    pub params: &'static [ParamKind],
}

/// Exact v1 kernel ABI table, shared with `compiler/accel/src/ptx.rs` and tested against the
/// embedded PTX entry points.
pub const KERNEL_ABI: &[KernelSignature] = &[
    KernelSignature {
        name: "add_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "sub_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "mul_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "div_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "scale_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
            ParamKind::F32,
        ],
    },
    KernelSignature {
        name: "relu_f32",
        params: &[ParamKind::U64, ParamKind::U64, ParamKind::I32],
    },
    KernelSignature {
        name: "sigmoid_f32",
        params: &[ParamKind::U64, ParamKind::U64, ParamKind::I32],
    },
    KernelSignature {
        name: "matmul_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
            ParamKind::I32,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "softmax_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "partial_sum_f32",
        params: &[ParamKind::U64, ParamKind::U64, ParamKind::I32],
    },
    KernelSignature {
        name: "partial_dot_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "combine_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
            ParamKind::I32,
            ParamKind::I32,
        ],
    },
    KernelSignature {
        name: "adamw_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
            ParamKind::F32,
            ParamKind::F32,
            ParamKind::F32,
            ParamKind::F32,
            ParamKind::F32,
            ParamKind::F32,
            ParamKind::F32,
        ],
    },
    KernelSignature {
        name: "gt_zero_f32",
        params: UN,
    },
    KernelSignature {
        name: "broadcast_f32",
        params: UN,
    },
    KernelSignature {
        name: "transpose_2d_f32",
        params: &[
            ParamKind::U64,
            ParamKind::U64,
            ParamKind::I32,
            ParamKind::I32,
        ],
    },
    KERNEL_F16_ADD,
    KERNEL_F16_SUB,
    KERNEL_F16_MUL,
    KERNEL_F16_DIV,
    KERNEL_F16_SCALE,
    KERNEL_F16_RELU,
    KERNEL_F16_SIGMOID,
    KERNEL_F16_MATMUL,
    KERNEL_BF16_ADD,
    KERNEL_BF16_SUB,
    KERNEL_BF16_MUL,
    KERNEL_BF16_DIV,
    KERNEL_BF16_SCALE,
    KERNEL_BF16_RELU,
    KERNEL_BF16_SIGMOID,
    KERNEL_BF16_MATMUL,
];

const BIN: &[ParamKind] = &[
    ParamKind::U64,
    ParamKind::U64,
    ParamKind::U64,
    ParamKind::I32,
];
const SCALE: &[ParamKind] = &[
    ParamKind::U64,
    ParamKind::U64,
    ParamKind::I32,
    ParamKind::F32,
];
const UN: &[ParamKind] = &[ParamKind::U64, ParamKind::U64, ParamKind::I32];
const MM: &[ParamKind] = &[
    ParamKind::U64,
    ParamKind::U64,
    ParamKind::U64,
    ParamKind::I32,
    ParamKind::I32,
    ParamKind::I32,
];

const KERNEL_F16_ADD: KernelSignature = KernelSignature {
    name: "add_f16",
    params: BIN,
};
const KERNEL_F16_SUB: KernelSignature = KernelSignature {
    name: "sub_f16",
    params: BIN,
};
const KERNEL_F16_MUL: KernelSignature = KernelSignature {
    name: "mul_f16",
    params: BIN,
};
const KERNEL_F16_DIV: KernelSignature = KernelSignature {
    name: "div_f16",
    params: BIN,
};
const KERNEL_F16_SCALE: KernelSignature = KernelSignature {
    name: "scale_f16",
    params: SCALE,
};
const KERNEL_F16_RELU: KernelSignature = KernelSignature {
    name: "relu_f16",
    params: UN,
};
const KERNEL_F16_SIGMOID: KernelSignature = KernelSignature {
    name: "sigmoid_f16",
    params: UN,
};
const KERNEL_F16_MATMUL: KernelSignature = KernelSignature {
    name: "matmul_f16",
    params: MM,
};
const KERNEL_BF16_ADD: KernelSignature = KernelSignature {
    name: "add_bf16",
    params: BIN,
};
const KERNEL_BF16_SUB: KernelSignature = KernelSignature {
    name: "sub_bf16",
    params: BIN,
};
const KERNEL_BF16_MUL: KernelSignature = KernelSignature {
    name: "mul_bf16",
    params: BIN,
};
const KERNEL_BF16_DIV: KernelSignature = KernelSignature {
    name: "div_bf16",
    params: BIN,
};
const KERNEL_BF16_SCALE: KernelSignature = KernelSignature {
    name: "scale_bf16",
    params: SCALE,
};
const KERNEL_BF16_RELU: KernelSignature = KernelSignature {
    name: "relu_bf16",
    params: UN,
};
const KERNEL_BF16_SIGMOID: KernelSignature = KernelSignature {
    name: "sigmoid_bf16",
    params: UN,
};
const KERNEL_BF16_MATMUL: KernelSignature = KernelSignature {
    name: "matmul_bf16",
    params: MM,
};

pub fn signature(name: &str) -> Option<&'static KernelSignature> {
    KERNEL_ABI.iter().find(|k| k.name == name)
}

/// One C-ABI argument for `cuLaunchKernel`.
#[derive(Debug, Clone, Copy)]
pub enum KernelParam {
    U64(u64),
    I32(i32),
    F32(f32),
}

impl KernelParam {
    fn kind(&self) -> ParamKind {
        match self {
            Self::U64(_) => ParamKind::U64,
            Self::I32(_) => ParamKind::I32,
            Self::F32(_) => ParamKind::F32,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union ParamSlot {
    u: u64,
    i: i32,
    f: f32,
}

/// Block size for the elementwise and matmul kernels.
pub const BLOCK: u32 = 256;
/// Threads per block for `partial_*` and `softmax_f32` (one 128-value block / one row per thread).
pub const REDUCE_BLOCK: u32 = 128;
/// Elements covered by one `partial_*` block (128 threads x 128 values).
pub const PARTIAL_SPAN: usize = 128 * 128;

pub fn grid_for_elementwise(n: usize) -> u32 {
    (n.div_ceil(BLOCK as usize)) as u32
}

pub fn grid_for_partials(n: usize) -> u32 {
    (n.div_ceil(PARTIAL_SPAN)) as u32
}

pub fn num_partials(n: usize) -> usize {
    grid_for_partials(n) as usize * REDUCE_BLOCK as usize
}

/// Cached `CUmodule` and its `CUfunction` entries for one `(ordinal, sm, ptx, mode)`.
#[derive(Debug)]
pub struct CachedModule {
    pub module: CUmodule,
    pub functions: HashMap<String, CUfunction>,
}

#[derive(Debug, Default)]
pub struct ModuleCache {
    entries: HashMap<(i32, u32, u64, MatmulMode), CachedModule>,
}

fn ptx_hash(ptx: &str) -> u64 {
    // FNV-1a over the PTX text; only used as a module cache key.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in ptx.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

impl ModuleCache {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns a cached `CUfunction`, loading and caching the module on the first call.
    pub fn function(
        &mut self,
        ctx: &CudaContext,
        name: &str,
        ptx: &str,
        allow_fma: bool,
    ) -> Result<CUfunction, CudaError> {
        let sm = ctx.sm();
        if sm < MIN_SM as u32 || sm < 80 {
            return Err(CudaError::new(format!(
                "cuda: device {} has compute capability sm_{sm:02}; Telvax CUDA kernels require sm_{MIN_SM} or newer",
                ctx.ordinal
            )));
        }
        let key = (ctx.ordinal, sm, ptx_hash(ptx), ctx.matmul_mode());
        if let Some(module) = self.entries.get(&key)
            && let Some(f) = module.functions.get(name)
        {
            return Ok(*f);
        }
        let c_ptx = CString::new(ptx)
            .map_err(|e| CudaError::new(format!("cuda: PTX text contains a NUL byte: {e}")))?;
        let mut jit_log = vec![0 as c_char; JIT_ERROR_LOG_BYTES];
        let mut log_size: c_uint = JIT_ERROR_LOG_BYTES as c_uint;
        let mut opt_level: c_uint = 3;
        let mut fma: c_uint = u32::from(allow_fma);
        let options: [c_uint; 4] = [
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_OPTIMIZATION_LEVEL,
            CU_JIT_FMA,
        ];
        let mut values: [*mut c_void; 4] = [
            jit_log.as_mut_ptr().cast(),
            (&mut log_size as *mut c_uint).cast(),
            (&mut opt_level as *mut c_uint).cast(),
            (&mut fma as *mut c_uint).cast(),
        ];
        let api = ctx.driver();
        let mut module: CUmodule = CUmodule::default();
        let rc = ctx.with_current(|| unsafe {
            (api.cuModuleLoadDataEx)(
                &mut module,
                c_ptx.as_ptr().cast(),
                options.len() as c_uint,
                options.as_ptr(),
                values.as_mut_ptr(),
            )
        })?;
        // Keep the NUL-terminated PTX alive until the driver has finished reading it.
        drop(c_ptx);
        if rc != CUDA_SUCCESS {
            let log = unsafe { CStr::from_ptr(jit_log.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let text = if log.trim().is_empty() {
                api.error_string(rc)
                    .unwrap_or_else(|| format!("CUresult {rc}"))
            } else {
                log
            };
            return Err(CudaError::new(format!(
                "cuda: cuModuleLoadDataEx failed for sm_{sm:02}: {text}"
            )));
        }
        let c_name = CString::new(name)
            .map_err(|e| CudaError::new(format!("cuda: invalid kernel name: {e}")))?;
        let mut func: CUfunction = CUfunction::default();
        let rc = ctx.with_current(|| unsafe {
            (api.cuModuleGetFunction)(&mut func, module, c_name.as_ptr())
        })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuModuleGetFunction", api));
        }
        let entry = self.entries.entry(key).or_insert_with(|| CachedModule {
            module,
            functions: HashMap::new(),
        });
        if entry.module != module {
            unsafe { (api.cuModuleUnload)(module) };
            return Ok(func);
        }
        entry.functions.insert(name.to_string(), func);
        Ok(func)
    }
}

impl CudaContext {
    /// Launches one PTX kernel with exact C-ABI `kernelParams`, `gridDim` and `blockDim`.
    pub fn launch(
        &self,
        name: &str,
        params: &[KernelParam],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<(), CudaError> {
        let sig = signature(name).ok_or_else(|| {
            CudaError::new(format!("cuda: no launch signature for kernel `{name}`"))
        })?;
        if sig.params.len() != params.len()
            || sig
                .params
                .iter()
                .zip(params)
                .any(|(want, got)| *want != got.kind())
        {
            return Err(CudaError::new(format!(
                "cuda: kernel `{name}` expects {:?}, got {:?}",
                sig.params,
                params.iter().map(KernelParam::kind).collect::<Vec<_>>()
            )));
        }
        let mut slots: Vec<ParamSlot> = Vec::with_capacity(params.len());
        for p in params {
            let mut slot = ParamSlot { u: 0 };
            match *p {
                KernelParam::U64(v) => slot.u = v,
                KernelParam::I32(v) => slot.i = v,
                KernelParam::F32(v) => slot.f = v,
            }
            slots.push(slot);
        }
        let mut ptrs: Vec<*mut c_void> = slots
            .iter()
            .map(|s| (s as *const ParamSlot).cast_mut().cast())
            .collect();
        let mut cache = self.module_cache.lock().unwrap_or_else(|e| e.into_inner());
        let func = cache.function(self, name, EMBEDDED_PTX, false)?;
        drop(cache);
        let api = self.driver();
        let rc = self.with_current(|| unsafe {
            (api.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                self.stream,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })?;
        if rc != CUDA_SUCCESS {
            return Err(CudaError::from_result(rc, "cuLaunchKernel", api));
        }
        self.record_launch();
        Ok(())
    }
}

/// Host reference for `partial_sum_f32` + `combine_f32`, bit-identical to `runtime/src/accum.rs`
/// (`BLOCK = 128`, ascending block sums, halving tree with odd tail last). Used by the stand-in
/// driver tests, where no real GPU executes the PTX.
pub fn partial_sum_f32(a: &[f32]) -> Vec<f32> {
    let blocks = num_partials(a.len());
    let mut partials = vec![0.0f32; blocks];
    for (b, slot) in partials.iter_mut().enumerate() {
        let mut total = 0.0f32;
        let base = b * 128;
        for j in 0..128 {
            let idx = base + j;
            if idx < a.len() {
                total = total + a[idx];
            }
        }
        *slot = total;
    }
    partials
}

pub fn partial_dot_f32(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    let blocks = num_partials(a.len());
    let mut partials = vec![0.0f32; blocks];
    for (blk, slot) in partials.iter_mut().enumerate() {
        let mut total = 0.0f32;
        let base = blk * 128;
        for j in 0..128 {
            let idx = base + j;
            if idx < a.len() {
                total = total + (a[idx] * b[idx]);
            }
        }
        *slot = total;
    }
    partials
}

/// Exact `combine` halving tree of `runtime/src/accum.rs`; `mean = true` divides by `(f32)n`.
pub fn combine_f32(partials: &[f32], n: usize, mean: bool) -> f32 {
    let mut totals = partials.to_vec();
    while totals.len() > 1 {
        let mut next = Vec::with_capacity(totals.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < totals.len() {
            next.push(totals[i] + totals[i + 1]);
            i += 2;
        }
        if i < totals.len() {
            next.push(totals[i]);
        }
        totals = next;
    }
    let total = totals[0];
    if mean { total / (n as f32) } else { total }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ptx_matches_the_launch_table() {
        let entries: Vec<&str> = EMBEDDED_PTX
            .lines()
            .filter_map(|l| l.strip_prefix(".visible .entry "))
            .map(|l| l.split('(').next().unwrap_or(l).trim())
            .collect();
        assert_eq!(entries.len(), KERNEL_ABI.len(), "{entries:?}");
        for sig in KERNEL_ABI {
            assert!(
                entries.contains(&sig.name),
                "missing {}: {entries:?}",
                sig.name
            );
        }
        assert!(!EMBEDDED_PTX.contains("atom.global.add.f32"));
        assert!(!EMBEDDED_PTX.contains("fma.rn.f32"));
        assert!(EMBEDDED_PTX.contains(".target sm_80"));
        assert!(EMBEDDED_PTX.contains(".address_size 64"));
    }

    #[test]
    fn partial_combine_matches_accum_pairwise_contract() {
        let mut xs = vec![1.0e16_f32, 1.0, -1.0, -1.0e16];
        xs.extend(std::iter::repeat_n(1.0e-8_f32, 300));
        xs.push(-3.0e-6_f32);
        for n in [4, 127, 128, 129, 255, 256, 257, 383, 384, 513, 4096] {
            let v: Vec<f32> = (0..n)
                .map(|i| match i % 4 {
                    0 => 1.0e16,
                    1 => 1.0,
                    2 => -1.0,
                    _ => -1.0e16,
                })
                .collect();
            let partials = partial_sum_f32(&v);
            assert_eq!(partials.len(), num_partials(n));
            let got = combine_f32(&partials, n, false);
            let want = crate::accum::pairwise_sum(&v);
            assert_eq!(got.to_bits(), want.to_bits(), "sum n={n}: {got} vs {want}");
            let mean_got = combine_f32(&partials, n, true);
            let mean_want = want / n as f32;
            assert_eq!(mean_got.to_bits(), mean_want.to_bits(), "mean n={n}");
            let dot_partials = partial_dot_f32(&v, &vec![1.0; n]);
            assert_eq!(
                combine_f32(&dot_partials, n, false).to_bits(),
                want.to_bits(),
                "dot n={n}"
            );
        }
        assert_eq!(
            combine_f32(&partial_sum_f32(&xs), xs.len(), false).to_bits(),
            crate::accum::pairwise_sum(&xs).to_bits()
        );
    }
}
