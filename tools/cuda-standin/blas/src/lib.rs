#![allow(non_snake_case)]
#![cfg(unix)]
#![allow(clippy::missing_safety_doc)]
//! `libtelvax_fake_cublasLt.so`: stand-in for the cuBLASLt C ABI on a GPU-less server.
//! Records descriptor attributes, heuristic results and matmul arguments; executes the row-major
//! to column-major mapped GEMM on the shared host mirror.

#![allow(non_snake_case, non_camel_case_types, unused_unsafe)]

use std::ffi::{c_char, c_int, c_void};

use telvax_cuda_standin_common as common;

const SUCCESS: c_int = 0;
const NOT_SUPPORTED: c_int = 13;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct Algo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct HeuristicResult {
    algo: Algo,
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

fn ok() -> c_int {
    match std::env::var("TELVAX_FAKE_CUBLASLT_FAIL")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        Some(rc) => rc,
        None => SUCCESS,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtCreate(lightHandle: *mut *mut c_void) -> c_int {
    unsafe {
        *lightHandle = 0x0000_0000_0000_c100 as *mut c_void;
        common::log(
            "cublasLtCreate",
            &[("handle", serde_json::json!(*lightHandle as u64))],
        );
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtDestroy(lightHandle: *mut c_void) -> c_int {
    common::log(
        "cublasLtDestroy",
        &[("handle", serde_json::json!(lightHandle as u64))],
    );
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtGetStatusName(status: c_int) -> *const c_char {
    let text = match status {
        0 => "CUBLAS_STATUS_SUCCESS",
        13 => "CUBLAS_STATUS_NOT_SUPPORTED",
        _ => "CUBLAS_STATUS_INTERNAL_ERROR",
    };
    std::ffi::CString::new(text).unwrap().into_raw()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtGetStatusString(status: c_int) -> *const c_char {
    let text = match status {
        0 => "operation succeeded",
        13 => "operation not supported",
        _ => "internal error",
    };
    std::ffi::CString::new(text).unwrap().into_raw()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescCreate(
    matmulDesc: *mut *mut c_void,
    computeType: c_int,
    scaleType: c_int,
) -> c_int {
    unsafe {
        let handle = 0x0000_0000_0000_a100u64 + common::desc_state_len("desc") as u64 + 1;
        *matmulDesc = handle as *mut c_void;
        common::log(
            "cublasLtMatmulDescCreate",
            &[
                ("desc", serde_json::json!(handle)),
                ("computeType", serde_json::json!(computeType)),
                ("scaleType", serde_json::json!(scaleType)),
            ],
        );
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescDestroy(matmulDesc: *mut c_void) -> c_int {
    unsafe {
        common::log(
            "cublasLtMatmulDescDestroy",
            &[("desc", serde_json::json!(matmulDesc as u64))],
        );
        SUCCESS
    }
}

#[allow(clippy::field_reassign_with_default)]
fn attr_json(bytes: &[u8], attr: c_int) -> serde_json::Value {
    match bytes.len() {
        4 => {
            let i = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if attr == 8 {
                serde_json::json!(i as u64)
            } else {
                serde_json::json!(i)
            }
        }
        8 => serde_json::json!(u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]))),
        _ => serde_json::json!(bytes),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulDescSetAttribute(
    matmulDesc: *mut c_void,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> c_int {
    unsafe {
        let bytes = std::slice::from_raw_parts(buf.cast::<u8>(), sizeInBytes).to_vec();
        common::set_attr("desc", matmulDesc as u64, attr, &bytes);
        common::log(
            "cublasLtMatmulDescSetAttribute",
            &[
                ("desc", serde_json::json!(matmulDesc as u64)),
                ("attr", serde_json::json!(attr)),
                ("value", attr_json(&bytes, attr)),
            ],
        );
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutCreate(
    matLayout: *mut *mut c_void,
    dtype: c_int,
    rows: u64,
    cols: u64,
    ld: i64,
) -> c_int {
    unsafe {
        let handle = 0x0000_0000_0000_b100u64 + common::desc_state_len("layout") as u64 + 1;
        *matLayout = handle as *mut c_void;
        common::set_layout_dims(handle, dtype, rows, cols, ld);
        common::log(
            "cublasLtMatrixLayoutCreate",
            &[
                ("layout", serde_json::json!(handle)),
                ("dtype", serde_json::json!(dtype)),
                ("rows", serde_json::json!(rows)),
                ("cols", serde_json::json!(cols)),
                ("ld", serde_json::json!(ld)),
            ],
        );
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutDestroy(matLayout: *mut c_void) -> c_int {
    unsafe {
        common::log(
            "cublasLtMatrixLayoutDestroy",
            &[("layout", serde_json::json!(matLayout as u64))],
        );
        SUCCESS
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatrixLayoutSetAttribute(
    matLayout: *mut c_void,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> c_int {
    unsafe {
        let bytes = std::slice::from_raw_parts(buf.cast::<u8>(), sizeInBytes).to_vec();
        common::set_attr("layout", matLayout as u64, attr, &bytes);
        common::log(
            "cublasLtMatrixLayoutSetAttribute",
            &[
                ("layout", serde_json::json!(matLayout as u64)),
                ("attr", serde_json::json!(attr)),
                ("value", attr_json(&bytes, attr)),
            ],
        );
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceCreate(pref: *mut *mut c_void) -> c_int {
    unsafe {
        *pref = 0x0000_0000_0000_c200 as *mut c_void;
        common::log("cublasLtMatmulPreferenceCreate", &[]);
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceDestroy(_pref: *mut c_void) -> c_int {
    common::log("cublasLtMatmulPreferenceDestroy", &[]);
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulPreferenceSetAttribute(
    pref: *mut c_void,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> c_int {
    unsafe {
        let bytes = std::slice::from_raw_parts(buf.cast::<u8>(), sizeInBytes).to_vec();
        common::set_attr("pref", pref as u64, attr, &bytes);
        common::log(
            "cublasLtMatmulPreferenceSetAttribute",
            &[
                ("attr", serde_json::json!(attr)),
                ("value", attr_json(&bytes, attr)),
            ],
        );
        ok()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmulAlgoGetHeuristic(
    lightHandle: *mut c_void,
    operationDesc: *mut c_void,
    Adesc: *mut c_void,
    Bdesc: *mut c_void,
    Cdesc: *mut c_void,
    Ddesc: *mut c_void,
    preference: *mut c_void,
    requestedAlgoCount: c_int,
    results: *mut HeuristicResult,
    returnCount: *mut c_int,
) -> c_int {
    unsafe {
        let rc = ok();
        let mut h = HeuristicResult {
            state: rc,
            workspace_size: 4096,
            waves_count: 1.0,
            ..Default::default()
        };
        h.algo.data[0] = 0x4c54_5648_0000_0001;
        if !results.is_null() && requestedAlgoCount > 0 {
            *results = h;
        }
        if !returnCount.is_null() {
            *returnCount = if rc == SUCCESS { 1 } else { 0 };
        }
        common::log(
            "cublasLtMatmulAlgoGetHeuristic",
            &[
                ("handle", serde_json::json!(lightHandle as u64)),
                ("operationDesc", serde_json::json!(operationDesc as u64)),
                ("Adesc", serde_json::json!(Adesc as u64)),
                ("Bdesc", serde_json::json!(Bdesc as u64)),
                ("Cdesc", serde_json::json!(Cdesc as u64)),
                ("Ddesc", serde_json::json!(Ddesc as u64)),
                ("preference", serde_json::json!(preference as u64)),
                ("requestedAlgoCount", serde_json::json!(requestedAlgoCount)),
                ("workspaceSize", serde_json::json!(4096)),
                ("algo", serde_json::json!(h.algo.data[0])),
                ("rc", serde_json::json!(rc)),
            ],
        );
        rc
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasLtMatmul(
    lightHandle: *mut c_void,
    computeDesc: *mut c_void,
    alpha: *const c_void,
    A: *const c_void,
    Adesc: *mut c_void,
    B: *const c_void,
    Bdesc: *mut c_void,
    beta: *const c_void,
    C: *const c_void,
    Cdesc: *mut c_void,
    D: *mut c_void,
    Ddesc: *mut c_void,
    algo: *const Algo,
    workspace: *mut c_void,
    workspaceSizeInBytes: usize,
    stream: *mut c_void,
) -> c_int {
    unsafe {
        let rc = ok();
        let a = alpha.cast::<f32>();
        let b = beta.cast::<f32>();
        let (alpha_v, beta_v) = if a.is_null() || b.is_null() {
            (1.0f32, 0.0f32)
        } else {
            (*a, *b)
        };
        let executed = if rc == SUCCESS {
            common::execute_cublas_matmul(
                A as u64,
                Adesc as u64,
                B as u64,
                Bdesc as u64,
                C as u64,
                Cdesc as u64,
                D as u64,
                Ddesc as u64,
                computeDesc as u64,
            )
        } else {
            false
        };
        common::log(
            "cublasLtMatmul",
            &[
                ("handle", serde_json::json!(lightHandle as u64)),
                ("computeDesc", serde_json::json!(computeDesc as u64)),
                ("alpha", serde_json::json!(alpha_v)),
                ("beta", serde_json::json!(beta_v)),
                ("A", serde_json::json!(A as u64)),
                ("Adesc", serde_json::json!(Adesc as u64)),
                ("B", serde_json::json!(B as u64)),
                ("Bdesc", serde_json::json!(Bdesc as u64)),
                ("C", serde_json::json!(C as u64)),
                ("D", serde_json::json!(D as u64)),
                (
                    "algo",
                    serde_json::json!(if algo.is_null() { 0 } else { (*algo).data[0] }),
                ),
                ("workspace", serde_json::json!(workspace as u64)),
                (
                    "workspaceSizeInBytes",
                    serde_json::json!(workspaceSizeInBytes),
                ),
                ("stream", serde_json::json!(stream as u64)),
                ("executed", serde_json::json!(executed)),
                ("rc", serde_json::json!(rc)),
            ],
        );
        rc
    }
}

#[allow(dead_code)]
fn _status_constant() -> c_int {
    NOT_SUPPORTED
}
