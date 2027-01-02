#![allow(non_snake_case)]
#![cfg(unix)]
#![allow(clippy::missing_safety_doc)]
//! `libtelvax_fake_cuda.so`: stand-in for the CUDA Driver API C ABI on a GPU-less server.
//! Records every call, mirrors device memory on the host and executes PTX kernel semantics.

#![allow(non_snake_case, unused_unsafe)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};

use telvax_cuda_standin_common as common;

static MODULES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u64, String>>> =
    std::sync::OnceLock::new();

fn modules() -> &'static std::sync::Mutex<std::collections::HashMap<u64, String>> {
    MODULES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

const SUCCESS: c_int = 0;
const OUT_OF_MEMORY: c_int = 2;
const INVALID_VALUE: c_int = 1;
const INVALID_SOURCE: c_int = 300;

fn cap() -> (i32, i32) {
    match std::env::var("TELVAX_FAKE_CUDA_CAP").as_deref() {
        Ok(v) => {
            let mut it = v.split(',');
            let maj = it.next().and_then(|s| s.parse().ok()).unwrap_or(12);
            let min = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            (maj, min)
        }
        Err(_) => (12, 0),
    }
}

fn name_of(ptr: *mut c_void) -> Option<String> {
    common::functions()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(ptr as u64))
        .cloned()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuInit(flags: c_uint) -> c_int {
    let rc = std::env::var("TELVAX_FAKE_CUDA_INIT_RESULT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(SUCCESS);
    common::log(
        "cuInit",
        &[
            ("flags", serde_json::json!(flags)),
            ("rc", serde_json::json!(rc)),
        ],
    );
    rc
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetCount(count: *mut c_int) -> c_int {
    unsafe {
        *count = 1;
        common::log("cuDeviceGetCount", &[("count", serde_json::json!(1))]);
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int {
    unsafe {
        *device = ordinal;
        common::log("cuDeviceGet", &[("ordinal", serde_json::json!(ordinal))]);
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> c_int {
    unsafe {
        let text = CString::new("Fake NVIDIA RTX 5090 (stand-in)").unwrap();
        let n = (len as usize).min(text.as_bytes().len() + 1);
        std::ptr::copy_nonoverlapping(text.as_ptr(), name, n.saturating_sub(1));
        *name.add(n.saturating_sub(1)) = 0;
        common::log("cuDeviceGetName", &[("device", serde_json::json!(dev))]);
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceComputeCapability(
    major: *mut c_int,
    minor: *mut c_int,
    dev: c_int,
) -> c_int {
    unsafe {
        let (maj, min) = cap();
        *major = maj;
        *minor = min;
        common::log(
            "cuDeviceComputeCapability",
            &[
                ("device", serde_json::json!(dev)),
                ("sm", serde_json::json!(maj * 10 + min)),
            ],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: c_int) -> c_int {
    unsafe {
        let (maj, min) = cap();
        *pi = match attrib {
            75 => maj,
            76 => min,
            _ => 0,
        };
        common::log(
            "cuDeviceGetAttribute",
            &[
                ("attrib", serde_json::json!(attrib)),
                ("device", serde_json::json!(dev)),
            ],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxCreate_v2(
    pctx: *mut *mut c_void,
    flags: c_uint,
    dev: c_int,
) -> c_int {
    unsafe {
        *pctx = 0x0000_0000_0000_c001 as *mut c_void;
        common::log(
            "cuCtxCreate_v2",
            &[
                ("flags", serde_json::json!(flags)),
                ("device", serde_json::json!(dev)),
            ],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxGetCurrent(pctx: *mut *mut c_void) -> c_int {
    unsafe {
        *pctx = 0x0000_0000_0000_c001 as *mut c_void;
        common::log("cuCtxGetCurrent", &[]);
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxSetCurrent(ctx: *mut c_void) -> c_int {
    common::log("cuCtxSetCurrent", &[("ctx", serde_json::json!(ctx as u64))]);
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxPushCurrent_v2(pctx: *mut *mut c_void) -> c_int {
    let ctx = unsafe { *pctx } as u64;
    common::log("cuCtxPushCurrent_v2", &[("ctx", serde_json::json!(ctx))]);
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxPopCurrent_v2(pctx: *mut *mut c_void) -> c_int {
    unsafe {
        *pctx = 0x0000_0000_0000_c001 as *mut c_void;
    }
    common::log("cuCtxPopCurrent_v2", &[]);
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuCtxDestroy_v2(ctx: *mut c_void) -> c_int {
    common::log("cuCtxDestroy_v2", &[("ctx", serde_json::json!(ctx as u64))]);
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> c_int {
    unsafe {
        if image.is_null() {
            return INVALID_VALUE;
        }
        let ptx = CStr::from_ptr(image.cast::<c_char>())
            .to_string_lossy()
            .into_owned();
        common::log(
            "cuModuleLoadData",
            &[
                ("ptx_bytes", serde_json::json!(ptx.len())),
                (
                    "entries",
                    serde_json::json!(
                        ptx.lines()
                            .filter(|l| l.starts_with(".visible .entry "))
                            .count()
                    ),
                ),
            ],
        );
        if std::env::var("TELVAX_FAKE_CUDA_JIT_LOG").is_ok() {
            return INVALID_SOURCE;
        }
        cuModuleLoadDataEx(module, image, 0, std::ptr::null(), std::ptr::null_mut())
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleLoadDataEx(
    module: *mut *mut c_void,
    image: *const c_void,
    numOptions: c_uint,
    options: *const c_uint,
    optionValues: *mut *mut c_void,
) -> c_int {
    unsafe {
        if image.is_null() {
            return INVALID_VALUE;
        }
        let ptx = CStr::from_ptr(image.cast::<c_char>())
            .to_string_lossy()
            .into_owned();
        let mut jit_opts = Vec::new();
        let mut log_ptr: *mut c_char = std::ptr::null_mut();
        let mut log_capacity = 0usize;
        for i in 0..numOptions as usize {
            let opt = *options.add(i);
            let val = *optionValues.add(i);
            jit_opts.push(serde_json::json!([
                opt,
                match opt {
                    5 | 6 | 7 | 9 | 24 => *(val.cast::<c_uint>()) as u64,
                    _ => val as u64,
                }
            ]));
            if opt == 5 {
                log_ptr = val.cast::<c_char>();
            }
            if opt == 6 {
                log_capacity = *(val.cast::<c_uint>()) as usize;
            }
        }
        common::log(
            "cuModuleLoadDataEx",
            &[
                ("ptx_bytes", serde_json::json!(ptx.len())),
                (
                    "entries",
                    serde_json::json!(
                        ptx.lines()
                            .filter(|l| l.starts_with(".visible .entry "))
                            .count()
                    ),
                ),
                ("jit_options", serde_json::Value::Array(jit_opts)),
            ],
        );
        if let Ok(log) = std::env::var("TELVAX_FAKE_CUDA_JIT_LOG") {
            if !log_ptr.is_null() && log_capacity > 0 {
                let bytes = log.as_bytes();
                let n = bytes.len().min(log_capacity - 1);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), log_ptr.cast::<u8>(), n);
                *log_ptr.add(n) = 0;
            }
            return INVALID_SOURCE;
        }
        let handle = 0x0000_0000_0000_b001 as *mut c_void;
        *module = handle;
        modules()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle as u64, ptx);
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleGetFunction(
    hfunc: *mut *mut c_void,
    hmod: *mut c_void,
    name: *const c_char,
) -> c_int {
    unsafe {
        let text = CStr::from_ptr(name).to_string_lossy().into_owned();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in text.as_bytes() {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
        let handle = (0x0000_0000_1000_0000u64 | (hash & 0x0000_ffff_ffff_ffff)) as *mut c_void;
        *hfunc = handle;
        common::functions()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle as u64, text.clone());
        common::log(
            "cuModuleGetFunction",
            &[
                ("module", serde_json::json!(hmod as u64)),
                ("name", serde_json::json!(text)),
            ],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuModuleUnload(hmod: *mut c_void) -> c_int {
    unsafe {
        modules()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(hmod as u64));
        common::log(
            "cuModuleUnload",
            &[("module", serde_json::json!(hmod as u64))],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuStreamCreate(phStream: *mut *mut c_void, flags: c_uint) -> c_int {
    unsafe {
        *phStream = 0x0000_0000_0000_e001 as *mut c_void;
        common::log("cuStreamCreate", &[("flags", serde_json::json!(flags))]);
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuStreamSynchronize(hStream: *mut c_void) -> c_int {
    common::log(
        "cuStreamSynchronize",
        &[("stream", serde_json::json!(hStream as u64))],
    );
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuStreamDestroy_v2(hStream: *mut c_void) -> c_int {
    common::log(
        "cuStreamDestroy_v2",
        &[("stream", serde_json::json!(hStream as u64))],
    );
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAlloc_v2(dptr: *mut u64, bytesize: usize) -> c_int {
    unsafe {
        if std::env::var("TELVAX_FAKE_CUDA_ALLOC_FAIL").is_ok() {
            common::log(
                "cuMemAlloc_v2",
                &[
                    ("bytes", serde_json::json!(bytesize)),
                    ("rc", serde_json::json!(OUT_OF_MEMORY)),
                ],
            );
            return OUT_OF_MEMORY;
        }
        let ptr = common::alloc_ptr(bytesize);
        *dptr = ptr;
        common::log(
            "cuMemAlloc_v2",
            &[
                ("ptr", serde_json::json!(ptr)),
                ("bytes", serde_json::json!(bytesize)),
            ],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemFree_v2(dptr: u64) -> c_int {
    unsafe {
        let ok = common::free_ptr(dptr);
        common::log(
            "cuMemFree_v2",
            &[
                ("ptr", serde_json::json!(dptr)),
                ("found", serde_json::json!(ok)),
            ],
        );
        if ok { SUCCESS } else { INVALID_VALUE }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(
    dstDevice: u64,
    srcHost: *const c_void,
    byteCount: usize,
) -> c_int {
    unsafe {
        let data = if byteCount == 0 || srcHost.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(srcHost.cast::<u8>(), byteCount).to_vec()
        };
        let ok = common::write_bytes(dstDevice, &data);
        common::log(
            "cuMemcpyHtoD_v2",
            &[
                ("dst", serde_json::json!(dstDevice)),
                ("bytes", serde_json::json!(byteCount)),
            ],
        );
        if ok { SUCCESS } else { INVALID_VALUE }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(
    dstHost: *mut c_void,
    srcDevice: u64,
    byteCount: usize,
) -> c_int {
    unsafe {
        let mut ok = true;
        if common::read_bytes(srcDevice, byteCount).is_none() {
            common::log(
                "fake_dtoh_fail",
                &[
                    ("ptr", serde_json::json!(srcDevice)),
                    ("bytes", serde_json::json!(byteCount)),
                ],
            );
        }
        if let Some(data) = common::read_bytes(srcDevice, byteCount)
            && !dstHost.is_null()
            && byteCount > 0
        {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dstHost.cast::<u8>(), byteCount);
        } else if byteCount > 0 {
            ok = false;
        }
        common::log(
            "cuMemcpyDtoH_v2",
            &[
                ("src", serde_json::json!(srcDevice)),
                ("bytes", serde_json::json!(byteCount)),
            ],
        );
        if ok { SUCCESS } else { INVALID_VALUE }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemcpyDtoD_v2(
    dstDevice: u64,
    srcDevice: u64,
    byteCount: usize,
) -> c_int {
    unsafe {
        let data = common::read_bytes(srcDevice, byteCount);
        let ok = data
            .as_ref()
            .is_some_and(|d| common::write_bytes(dstDevice, d));
        common::log(
            "cuMemcpyDtoD_v2",
            &[
                ("dst", serde_json::json!(dstDevice)),
                ("src", serde_json::json!(srcDevice)),
                ("bytes", serde_json::json!(byteCount)),
            ],
        );
        if ok { SUCCESS } else { INVALID_VALUE }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemsetD32_v2(dstDevice: u64, ui: c_uint, n: usize) -> c_int {
    unsafe {
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            bytes.extend_from_slice(&ui.to_le_bytes());
        }
        let ok = common::write_bytes(dstDevice, &bytes);
        common::log(
            "cuMemsetD32_v2",
            &[
                ("dst", serde_json::json!(dstDevice)),
                ("value", serde_json::json!(ui)),
                ("words", serde_json::json!(n)),
            ],
        );
        if ok { SUCCESS } else { INVALID_VALUE }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuLaunchKernel(
    f: *mut c_void,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: *mut c_void,
    kernelParams: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> c_int {
    unsafe {
        let name = name_of(f).unwrap_or_else(|| "<unknown>".into());
        // Parameter counts follow the exact kernel ABI table in runtime/src/cuda/launch.rs.
        let nparams = match name.as_str() {
            "add_f32" | "sub_f32" | "mul_f32" | "div_f32" | "add_f16" | "sub_f16" | "mul_f16"
            | "div_f16" | "add_bf16" | "sub_bf16" | "mul_bf16" | "div_bf16" | "scale_f32"
            | "scale_f16" | "scale_bf16" | "softmax_f32" | "partial_dot_f32" => 4,
            "relu_f32" | "sigmoid_f32" | "relu_f16" | "sigmoid_f16" | "relu_bf16"
            | "sigmoid_bf16" | "partial_sum_f32" => 3,
            "matmul_f32" | "matmul_f16" | "matmul_bf16" | "combine_f32" => match name.as_str() {
                "combine_f32" => 5,
                _ => 6,
            },
            "adamw_f32" => 15,
            "gt_zero_f32" | "broadcast_f32" => 3,
            "transpose_2d_f32" => 4,
            _ => 0,
        };
        let params: Vec<*const c_void> = if kernelParams.is_null() {
            Vec::new()
        } else {
            (0..nparams)
                .map(|i| *kernelParams.add(i) as *const c_void)
                .collect()
        };
        let ok = common::execute_kernel(
            &name,
            &params,
            (gridDimX, gridDimY, gridDimZ),
            (blockDimX, blockDimY, blockDimZ),
        );
        common::log(
            "cuLaunchKernel",
            &[
                ("name", serde_json::json!(name)),
                ("grid", serde_json::json!([gridDimX, gridDimY, gridDimZ])),
                (
                    "block",
                    serde_json::json!([blockDimX, blockDimY, blockDimZ]),
                ),
                ("sharedMemBytes", serde_json::json!(sharedMemBytes)),
                ("stream", serde_json::json!(hStream as u64)),
                ("extra_null", serde_json::json!(extra.is_null())),
                (
                    "params",
                    serde_json::Value::Array(
                        params
                            .iter()
                            .enumerate()
                            .map(|(i, p)| {
                                let bits = if (*p).is_null() {
                                    0u64
                                } else {
                                    unsafe { *(p.cast::<u64>()) }
                                };
                                serde_json::json!({"i": i, "bits": bits})
                            })
                            .collect(),
                    ),
                ),
                ("executed", serde_json::json!(ok)),
            ],
        );
        if ok { SUCCESS } else { INVALID_VALUE }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuGetErrorName(error: c_int, pstr: *mut *const c_char) -> c_int {
    unsafe {
        let text = match error {
            0 => "CUDA_SUCCESS",
            1 => "CUDA_ERROR_INVALID_VALUE",
            2 => "CUDA_ERROR_OUT_OF_MEMORY",
            100 => "CUDA_ERROR_NO_DEVICE",
            101 => "CUDA_ERROR_INVALID_DEVICE",
            300 => "CUDA_ERROR_INVALID_SOURCE",
            _ => "CUDA_ERROR_UNKNOWN",
        };
        *pstr = CString::new(text).unwrap().into_raw();
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuGetErrorString(error: c_int, pstr: *mut *const c_char) -> c_int {
    unsafe {
        let text = match error {
            0 => "no error",
            1 => "invalid argument",
            2 => "out of memory",
            100 => "no CUDA-capable device is detected",
            101 => "invalid device ordinal",
            300 => "invalid device source image",
            _ => "unknown error",
        };
        *pstr = CString::new(text).unwrap().into_raw();
        SUCCESS
    }
}
