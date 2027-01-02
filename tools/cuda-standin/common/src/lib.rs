#![allow(non_snake_case)]
#![cfg(unix)]
#![allow(clippy::missing_safety_doc)]
//! Shared stand-in state for `libtelvax_fake_cuda.so` and `libtelvax_fake_cublasLt.so`.
//!
//! The two `cdylib`s are independent shared objects, so Rust `static`s are not shared between
//! them. Device allocations and their host mirror therefore live in a memory-mapped file keyed off
//! `TELVAX_FAKE_CUDA_RECORD` (`MAP_SHARED`), giving both stand-ins the same `CUdeviceptr` mirror.
//! Every call is logged as JSON lines to that record file. No real CUDA hardware or toolkit is
//! involved.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use half::{bf16, f16};

const BASE: u64 = 0x0000_7000_0000_0000;
const MAGIC: u64 = 0x54455658_5f46414b;
const STATE_SIZE: usize = 256 * 1024 * 1024;
const TABLE_OFF: usize = 65536;
const MAX_ALLOCS: usize = 4096;
const DATA_OFF: usize = 131072;
const MAX_DATA: u64 = (STATE_SIZE - DATA_OFF) as u64;

static NEXT_PTR: AtomicU64 = AtomicU64::new(BASE);
static RECORD: OnceLock<Mutex<Option<std::fs::File>>> = OnceLock::new();
struct ShmPtr(*mut u8);
unsafe impl Send for ShmPtr {}
unsafe impl Sync for ShmPtr {}

static SHM: OnceLock<ShmPtr> = OnceLock::new();
static EVENT_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct DescState {
    desc_attrs: HashMap<u64, HashMap<i32, Vec<u8>>>,
    layout_attrs: HashMap<u64, HashMap<i32, Vec<u8>>>,
    pref_attrs: HashMap<u64, HashMap<i32, Vec<u8>>>,
    layout_dims: HashMap<u64, (i32, u64, u64, i64)>,
}

static DESC: OnceLock<Mutex<DescState>> = OnceLock::new();

fn desc() -> &'static Mutex<DescState> {
    DESC.get_or_init(|| Mutex::new(DescState::default()))
}

pub fn functions() -> &'static Mutex<HashMap<u64, String>> {
    // Safe accessor used by the driver stand-in via `desc()`, exposed as a separate static map.
    static FNS: OnceLock<Mutex<HashMap<u64, String>>> = OnceLock::new();
    FNS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn record_file() -> &'static Mutex<Option<std::fs::File>> {
    RECORD.get_or_init(|| {
        Mutex::new(
            std::env::var("TELVAX_FAKE_CUDA_RECORD")
                .ok()
                .and_then(|p| OpenOptions::new().create(true).append(true).open(p).ok()),
        )
    })
}

/// Appends one JSON event line. Safe to call from any `extern "C"` entry point.
pub fn log(event: &str, fields: &[(&str, serde_json::Value)]) {
    let Some(_) = record_file()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    else {
        return;
    };
    let mut obj = serde_json::Map::new();
    obj.insert(
        "seq".into(),
        serde_json::json!(EVENT_SEQ.fetch_add(1, Ordering::Relaxed)),
    );
    obj.insert("event".into(), serde_json::json!(event));
    for (k, v) in fields {
        obj.insert((*k).into(), v.clone());
    }
    let line = serde_json::to_string(&obj).unwrap_or_default();
    let mut guard = record_file().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = guard.as_mut() {
        let _ = writeln!(f, "{line}");
        let _ = f.flush();
    }
}

/// Reads all recorded events as JSON values.
pub fn events() -> Vec<serde_json::Value> {
    let Ok(text) = std::env::var("TELVAX_FAKE_CUDA_RECORD") else {
        return Vec::new();
    };
    let Ok(body) = std::fs::read_to_string(text) else {
        return Vec::new();
    };
    body.lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

fn shm() -> *mut u8 {
    static RESET: OnceLock<()> = OnceLock::new();
    let base = SHM
        .get_or_init(|| unsafe {
            let record = std::env::var("TELVAX_FAKE_CUDA_RECORD")
                .unwrap_or_else(|_| "/tmp/telvax_fake_cuda_record.jsonl".into());
            let path = format!("{record}.state");
            let file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(path)
                .expect("open stand-in shared mirror");
            file.set_len(STATE_SIZE as u64)
                .expect("size stand-in shared mirror");
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                STATE_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            );
            assert_ne!(ptr, libc::MAP_FAILED, "mmap stand-in shared mirror");
            ShmPtr(ptr.cast::<u8>())
        })
        .0;
    RESET.get_or_init(|| unsafe {
        // Both cdylibs share one process, so they must agree on a single reset. The run id
        // changes for every test process, clearing stale entries from earlier runs.
        let run_id = std::env::var("TELVAX_FAKE_CUDA_RUN_ID")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(std::process::id() as u64);
        if *base.add(16).cast::<u64>() != run_id || *base.cast::<u64>() != MAGIC {
            *base.cast::<u64>() = MAGIC;
            *base.add(8).cast::<u64>() = BASE;
            *base.add(16).cast::<u64>() = run_id;
            for i in 0..MAX_ALLOCS {
                *base.add(TABLE_OFF + i * 16).cast::<u64>() = 0;
                *base.add(TABLE_OFF + i * 16 + 8).cast::<u64>() = 0;
            }
        }
    });
    base
}

fn table_entry(slot: usize) -> *mut u64 {
    unsafe { shm().add(TABLE_OFF + slot * 16).cast::<u64>() }
}

fn slot_of(ptr: u64) -> Option<usize> {
    if ptr < BASE || (ptr - BASE) % 256 != 0 {
        return None;
    }
    for i in 0..MAX_ALLOCS {
        // SAFETY: shared mapping is live for the process lifetime.
        let entry = table_entry(i);
        if unsafe { *entry } == ptr {
            return Some(i);
        }
    }
    None
}

fn data_ptr(ptr: u64) -> Option<*mut u8> {
    let slot = slot_of(ptr)?;
    let base = unsafe { shm().add(DATA_OFF) };
    let off = ptr - BASE;
    if off >= MAX_DATA {
        return None;
    }
    let _ = slot;
    Some(unsafe { base.add(off as usize) })
}

/// 256-byte aligned synthetic `CUdeviceptr` backed by the shared mirror.
pub fn alloc_ptr(bytes: usize) -> u64 {
    assert!(
        bytes as u64 <= MAX_DATA,
        "stand-in mirror capacity exceeded"
    );
    // Bump both our local counter and the shared counter so both cdylibs agree.
    let shared = unsafe { shm().add(8).cast::<u64>() };
    let start = unsafe { *shared }.max(BASE);
    let mut cursor = start;
    let mut slot = None;
    for i in 0..MAX_ALLOCS {
        let entry = table_entry(i);
        if unsafe { *entry } == 0 {
            slot = Some(i);
            break;
        }
        let allocated = unsafe { *entry.add(1) };
        cursor = cursor.max(BASE + ((allocated + 255) & !255));
    }
    let ptr = (cursor + 255) & !255;
    assert!(
        ptr - BASE + bytes as u64 <= MAX_DATA,
        "stand-in mirror out of memory"
    );
    let i = slot.expect("stand-in allocation table full");
    unsafe {
        *table_entry(i) = ptr;
        *table_entry(i).add(1) = bytes as u64;
        *shared = ptr + ((bytes as u64 + 255) & !255);
    }
    NEXT_PTR.fetch_max(ptr, Ordering::Relaxed);
    if let Some(dst) = data_ptr(ptr) {
        unsafe { std::ptr::write_bytes(dst, 0, bytes) };
    }
    ptr
}

pub fn free_ptr(ptr: u64) -> bool {
    let Some(i) = slot_of(ptr) else { return false };
    unsafe {
        *table_entry(i) = 0;
        *table_entry(i).add(1) = 0;
    }
    true
}

pub fn read_bytes(ptr: u64, len: usize) -> Option<Vec<u8>> {
    let slot = slot_of(ptr)?;
    let alloc_len = unsafe { *table_entry(slot).add(1) } as usize;
    if len > alloc_len {
        return None;
    }
    let src = data_ptr(ptr)?;
    Some(unsafe { std::slice::from_raw_parts(src, len) }.to_vec())
}

pub fn write_bytes(ptr: u64, data: &[u8]) -> bool {
    let Some(slot) = slot_of(ptr) else {
        return false;
    };
    let alloc_len = unsafe { *table_entry(slot).add(1) } as usize;
    if data.len() > alloc_len {
        return false;
    }
    let dst = data_ptr(ptr).expect("valid slot");
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
    true
}

pub fn read_f32(ptr: u64, n: usize) -> Option<Vec<f32>> {
    let bytes = read_bytes(ptr, n * 4)?;
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

pub fn write_f32(ptr: u64, v: &[f32]) -> bool {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    write_bytes(ptr, &bytes)
}

fn read_half_bits(ptr: u64, n: usize, suffix: &str) -> Option<Vec<f32>> {
    let bytes = read_bytes(ptr, n * 2)?;
    Some(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                if suffix == "f16" {
                    f16::from_bits(bits).to_f32()
                } else {
                    bf16::from_bits(bits).to_f32()
                }
            })
            .collect(),
    )
}

fn write_half_bits(ptr: u64, v: &[f32], suffix: &str) -> bool {
    let mut bytes = Vec::with_capacity(v.len() * 2);
    for x in v {
        let bits = if suffix == "f16" {
            f16::from_f32(*x).to_bits()
        } else {
            bf16::from_f32(*x).to_bits()
        };
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    write_bytes(ptr, &bytes)
}

fn read_vec(ptr: u64, n: usize, suffix: &str) -> Option<Vec<f32>> {
    if suffix == "f32" {
        read_f32(ptr, n)
    } else {
        read_half_bits(ptr, n, suffix)
    }
}

fn write_vec(ptr: u64, v: &[f32], suffix: &str) -> bool {
    if suffix == "f32" {
        write_f32(ptr, v)
    } else {
        write_half_bits(ptr, v, suffix)
    }
}

fn param_u64(params: &[*const c_void], i: usize) -> Option<u64> {
    Some(unsafe { *(params.get(i)?.cast::<u64>()) })
}

fn param_i32(params: &[*const c_void], i: usize) -> Option<i32> {
    Some(unsafe { *(params.get(i)?.cast::<i32>()) })
}

fn param_f32(params: &[*const c_void], i: usize) -> Option<f32> {
    Some(unsafe { *(params.get(i)?.cast::<f32>()) })
}

/// Exact `combine` tree of `runtime/src/accum.rs` (halving left-to-right, odd tail last).
pub fn combine_f32(mut totals: Vec<f32>, n: usize, mean: bool) -> f32 {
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

/// Executes one PTX kernel's documented semantics on the shared host mirror.
pub fn execute_kernel(
    name: &str,
    params: &[*const c_void],
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
) -> bool {
    let (op, suffix) = name.rsplit_once('_').unwrap_or((name, "f32"));
    let _ = (grid, block);
    match op {
        "add" | "sub" | "mul" | "div" => {
            let (Some(a), Some(b), Some(out), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_u64(params, 2),
                param_i32(params, 3),
            ) else {
                return false;
            };
            let (Some(x), Some(y)) = (
                read_vec(a, n as usize, suffix),
                read_vec(b, n as usize, suffix),
            ) else {
                return false;
            };
            let r: Vec<f32> = x
                .iter()
                .zip(&y)
                .map(|(x, y)| match op {
                    "add" => x + y,
                    "sub" => x - y,
                    "mul" => x * y,
                    _ => x / y,
                })
                .collect();
            write_vec(out, &r, suffix)
        }
        "scale" => {
            let (Some(a), Some(out), Some(n), Some(s)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
                param_f32(params, 3),
            ) else {
                return false;
            };
            let Some(x) = read_vec(a, n as usize, suffix) else {
                return false;
            };
            write_vec(out, &x.iter().map(|v| v * s).collect::<Vec<_>>(), suffix)
        }
        "relu" | "sigmoid" => {
            let (Some(a), Some(out), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
            ) else {
                return false;
            };
            let Some(x) = read_vec(a, n as usize, suffix) else {
                return false;
            };
            let r: Vec<f32> = x
                .iter()
                .map(|&v| {
                    if op == "relu" {
                        v.max(0.0)
                    } else {
                        let e = (-v * std::f32::consts::LOG2_E).exp2();
                        1.0 / (e + 1.0)
                    }
                })
                .collect();
            write_vec(out, &r, suffix)
        }
        "matmul" => {
            let (Some(a), Some(b), Some(out), Some(m), Some(k), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_u64(params, 2),
                param_i32(params, 3),
                param_i32(params, 4),
                param_i32(params, 5),
            ) else {
                return false;
            };
            let (m, k, n) = (m as usize, k as usize, n as usize);
            let Some(av) = read_vec(a, m * k, suffix) else {
                return false;
            };
            let Some(bv) = read_vec(b, k * n, suffix) else {
                return false;
            };
            let mut outv = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let nblocks = k.div_ceil(128);
                    let mut totals = Vec::with_capacity(nblocks);
                    for blk in 0..nblocks {
                        let mut acc = 0.0f32;
                        for j in 0..128 {
                            let p = blk * 128 + j;
                            if p < k {
                                acc += av[row * k + p] * bv[p * n + col];
                            }
                        }
                        totals.push(acc);
                    }
                    outv[row * n + col] = combine_f32(totals, k, false);
                }
            }
            write_vec(out, &outv, suffix)
        }
        "softmax" => {
            let (Some(a), Some(out), Some(rows), Some(cols)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
                param_i32(params, 3),
            ) else {
                return false;
            };
            let (rows, cols) = (rows as usize, cols as usize);
            let Some(v) = read_f32(a, rows * cols) else {
                return false;
            };
            let mut outv = v.clone();
            for r in 0..rows {
                let off = r * cols;
                let mx = v[off..off + cols]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = v[off..off + cols].iter().map(|&x| (x - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for c in 0..cols {
                    outv[off + c] = ex[c] / sum;
                }
            }
            write_f32(out, &outv)
        }
        "partial_sum" => {
            let (Some(a), Some(partials), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
            ) else {
                return false;
            };
            let Some(x) = read_f32(a, n as usize) else {
                return false;
            };
            write_f32(partials, &partial_sum_ref(&x))
        }
        "partial_dot" => {
            let (Some(a), Some(b), Some(partials), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_u64(params, 2),
                param_i32(params, 3),
            ) else {
                return false;
            };
            let n = n as usize;
            let (Some(x), Some(y)) = (read_f32(a, n), read_f32(b, n)) else {
                return false;
            };
            let prod: Vec<f32> = x.iter().zip(&y).map(|(x, y)| x * y).collect();
            write_f32(partials, &partial_sum_ref(&prod))
        }
        "combine" => {
            let (Some(partials), Some(out), Some(num_partials), Some(n), Some(mean)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
                param_i32(params, 3),
                param_i32(params, 4),
            ) else {
                return false;
            };
            let Some(mut p) = read_f32(partials, num_partials as usize) else {
                return false;
            };
            let r = combine_f32(std::mem::take(&mut p), n as usize, mean != 0);
            write_f32(out, &[r])
        }
        "gt_zero" => {
            let (Some(a), Some(out), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
            ) else {
                return false;
            };
            let Some(x) = read_vec(a, n as usize, suffix) else {
                return false;
            };
            write_vec(
                out,
                &x.iter()
                    .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
                    .collect::<Vec<_>>(),
                suffix,
            )
        }
        "broadcast" => {
            let (Some(a), Some(out), Some(n)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
            ) else {
                return false;
            };
            let Some(v) = read_f32(a, 1) else {
                return false;
            };
            write_vec(out, &vec![v[0]; n as usize], suffix)
        }
        "transpose_2d" => {
            let (Some(a), Some(out), Some(rows), Some(cols)) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_i32(params, 2),
                param_i32(params, 3),
            ) else {
                return false;
            };
            let (rows, cols) = (rows as usize, cols as usize);
            let Some(v) = read_vec(a, rows * cols, suffix) else {
                return false;
            };
            let mut outv = vec![0.0; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    outv[c * rows + r] = v[r * cols + c];
                }
            }
            write_vec(out, &outv, suffix)
        }
        "adamw" => {
            let (
                Some(p),
                Some(g),
                Some(m),
                Some(v),
                Some(op_),
                Some(om),
                Some(ov),
                Some(n),
                Some(lr),
                Some(b1),
                Some(b2),
                Some(eps),
                Some(wd),
                Some(c1),
                Some(c2),
            ) = (
                param_u64(params, 0),
                param_u64(params, 1),
                param_u64(params, 2),
                param_u64(params, 3),
                param_u64(params, 4),
                param_u64(params, 5),
                param_u64(params, 6),
                param_i32(params, 7),
                param_f32(params, 8),
                param_f32(params, 9),
                param_f32(params, 10),
                param_f32(params, 11),
                param_f32(params, 12),
                param_f32(params, 13),
                param_f32(params, 14),
            )
            else {
                return false;
            };
            let n = n as usize;
            let (Some(pv), Some(gv), Some(mv), Some(vv)) = (
                read_f32(p, n),
                read_f32(g, n),
                read_f32(m, n),
                read_f32(v, n),
            ) else {
                return false;
            };
            let mut out_p = vec![0.0; n];
            let mut out_m = vec![0.0; n];
            let mut out_v = vec![0.0; n];
            for i in 0..n {
                let mn = b1 * mv[i] + (1.0 - b1) * gv[i];
                let vn = b2 * vv[i] + (1.0 - b2) * gv[i] * gv[i];
                let step = (mn / c1) / ((vn / c2).sqrt() + eps);
                out_p[i] = pv[i] - lr * (step + wd * pv[i]);
                out_m[i] = mn;
                out_v[i] = vn;
            }
            write_f32(op_, &out_p) && write_f32(om, &out_m) && write_f32(ov, &out_v)
        }
        _ => false,
    }
}

pub fn partial_sum_ref(a: &[f32]) -> Vec<f32> {
    let mut partials = vec![0.0f32; a.len().div_ceil(16384) * 128];
    for (b, slot) in partials.iter_mut().enumerate() {
        let mut total = 0.0f32;
        for j in 0..128 {
            let idx = b * 128 + j;
            if idx < a.len() {
                total += a[idx];
            }
        }
        *slot = total;
    }
    partials
}

pub fn desc_state_len(which: &str) -> usize {
    let g = desc().lock().unwrap_or_else(|e| e.into_inner());
    match which {
        "desc" => g.desc_attrs.len(),
        _ => g.layout_dims.len(),
    }
}

pub fn set_attr(map: &str, handle: u64, attr: i32, bytes: &[u8]) {
    let mut g = desc().lock().unwrap_or_else(|e| e.into_inner());
    let table = match map {
        "desc" => &mut g.desc_attrs,
        "layout" => &mut g.layout_attrs,
        _ => &mut g.pref_attrs,
    };
    table
        .entry(handle)
        .or_default()
        .insert(attr, bytes.to_vec());
}

pub fn get_attr(map: &str, handle: u64, attr: i32) -> Option<Vec<u8>> {
    let g = desc().lock().unwrap_or_else(|e| e.into_inner());
    let table = match map {
        "desc" => &g.desc_attrs,
        "layout" => &g.layout_attrs,
        _ => &g.pref_attrs,
    };
    table.get(&handle)?.get(&attr).cloned()
}

pub fn set_layout_dims(handle: u64, dtype: i32, rows: u64, cols: u64, ld: i64) {
    desc()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .layout_dims
        .insert(handle, (dtype, rows, cols, ld));
}

pub fn layout_dims(handle: u64) -> Option<(i32, u64, u64, i64)> {
    desc()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .layout_dims
        .get(&handle)
        .copied()
}

/// Column-major GEMM with row-major Telvax descriptor mapping (see `runtime/src/cuda/gemm.rs`).
#[allow(clippy::too_many_arguments)]
pub fn execute_cublas_matmul(
    a: u64,
    adesc: u64,
    b: u64,
    bdesc: u64,
    _c: u64,
    _cdesc: u64,
    d: u64,
    ddesc: u64,
    desc: u64,
) -> bool {
    let (Some((_, n, k, lda)), Some((_, k2, m, ldb)), Some((_, n2, m2, ldc))) =
        (layout_dims(adesc), layout_dims(bdesc), layout_dims(ddesc))
    else {
        log(
            "fake_gemm_fail",
            &[("reason", serde_json::json!("layout_dims"))],
        );
        return false;
    };
    if k != k2 || n != n2 || m != m2 {
        return false;
    }
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let (lda, ldb, ldc) = (lda as usize, ldb as usize, ldc as usize);
    let Some(ac) = read_f32(a, n * k) else {
        return false;
    };
    let Some(bc) = read_f32(b, k * m) else {
        return false;
    };
    let bias: Option<Vec<f32>> = get_attr("desc", desc, 8)
        .and_then(|v| {
            v.get(..8)
                .and_then(|s| s.try_into().ok())
                .map(u64::from_le_bytes)
        })
        .and_then(|ptr| read_f32(ptr, n));
    let epilogue: u32 = get_attr("desc", desc, 7)
        .and_then(|v| {
            v.get(..4)
                .and_then(|s| s.try_into().ok())
                .map(u32::from_le_bytes)
        })
        .unwrap_or(1);
    let mut dc = vec![0.0f32; n * m];
    for col in 0..m {
        for row in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                let av = ac.get(p * lda + row).copied().unwrap_or(0.0);
                let bv = bc.get(col * ldb + p).copied().unwrap_or(0.0);
                acc += av * bv;
            }
            if let Some(bias) = &bias {
                acc += bias[row];
                if epilogue & 2 != 0 {
                    acc = acc.max(0.0);
                }
            }
            dc[col * ldc + row] = acc;
        }
    }
    write_f32(d, &dc)
}
