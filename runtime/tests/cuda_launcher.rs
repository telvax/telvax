//! Stand-in driver and cuBLASLt tests for the RFC 0049 (a) server-compileable slice.
//!
//! No NVIDIA GPU or CUDA toolkit is needed: `libtelvax_fake_cuda.so` and
//! `libtelvax_fake_cublasLt.so` implement the exact C ABI, record every call as JSON lines and
//! execute kernel/GEMM semantics on a host mirror so arithmetic can be verified end to end.
#![cfg(feature = "cuda")]

fn set_var(k: &str, v: impl AsRef<std::ffi::OsStr>) {
    unsafe { std::env::set_var(k, v) }
}

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use telvax_runtime::cuda::blas::{
    CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLASLT_EPILOGUE_BIAS, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
    CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_MATMUL_DESC_FAST_ACCUM, CUBLASLT_MATMUL_DESC_TRANSA,
    CUBLASLT_MATMUL_DESC_TRANSB, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUDA_R_32F,
    DEFAULT_WORKSPACE_BYTES,
};
use telvax_runtime::cuda::driver::{self, DriverApi};
use telvax_runtime::cuda::gemm;
use telvax_runtime::cuda::launch::{
    EMBEDDED_PTX, KERNEL_ABI, combine_f32, num_partials, partial_dot_f32, partial_sum_f32,
};
use telvax_runtime::cuda::{CudaBuffer, CudaContext, CudaDType, GemmEpilogue, MatmulMode};

fn target_debug() -> PathBuf {
    PathBuf::from(std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| "../target".into()))
        .join("debug")
}

static LOCK: Mutex<()> = Mutex::new(());

fn setup() -> (MutexGuard<'static, ()>, Arc<CudaContext>, PathBuf) {
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = target_debug();
    let record = dir.join("telvax_fake_cuda_record.jsonl");
    set_var("TELVAX_FAKE_CUDA_RECORD", &record);
    let _ = std::fs::File::create(&record);
    let run_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    if std::env::var("TELVAX_FAKE_CUDA_RUN_ID").is_err() {
        set_var("TELVAX_FAKE_CUDA_RUN_ID", run_id.to_string());
    }
    set_var("TELVAX_CUDA_PATH", dir.join("libtelvax_fake_cuda.so"));
    set_var(
        "TELVAX_CUBLASLT_PATH",
        dir.join("libtelvax_fake_cublasLt.so"),
    );
    let api: &'static DriverApi = Box::leak(Box::new(
        DriverApi::open(&dir.join("libtelvax_fake_cuda.so")).unwrap(),
    ));
    let ctx = Arc::new(CudaContext::init(api, 0, MatmulMode::Deterministic).unwrap());
    (guard, ctx, record)
}

fn events(record: &std::path::Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(record)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

fn f32_data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed % 37) as f32 - 18.0) / 13.0)
        .collect()
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-4 * (1.0 + x.abs()), "{x} vs {y}");
    }
}

#[test]
fn abi_symbols_jit_options_launch_params_and_buffer_accounting() {
    let (_guard, ctx, record) = setup();
    assert_eq!(ctx.sm(), 120);
    assert!(ctx.name.contains("RTX 5090"));
    let before = events(&record);
    assert!(
        before
            .iter()
            .any(|e| e["event"] == "cuInit" && e["flags"] == 0)
    );
    assert!(
        before
            .iter()
            .any(|e| e["event"] == "cuCtxCreate_v2" && e["flags"] == 0)
    );
    assert!(
        before
            .iter()
            .any(|e| e["event"] == "cuStreamCreate" && e["flags"] == 1)
    );
    assert!(
        before
            .iter()
            .any(|e| e["event"] == "cuDeviceComputeCapability" && e["sm"] == 120)
    );

    let n = 512usize;
    let a = Arc::new(CudaBuffer::from_f32(&ctx, &f32_data(n, 11)).unwrap());
    let b = Arc::new(CudaBuffer::from_f32(&ctx, &f32_data(n, 7)).unwrap());
    let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, n * 4).unwrap());
    let want: Vec<f32> = a
        .download_vec()
        .iter()
        .zip(b.download_vec())
        .map(|(x, y)| x + y)
        .collect();
    gemm::elementwise(&ctx, "add", CudaDType::F32, &a, Some(&b), &out, n, 0.0).unwrap();
    let mut got = vec![0.0f32; n];
    out.download_f32(&mut got).unwrap();
    close(&want, &got);

    let e = events(&record);
    let jit = e
        .iter()
        .find(|e| e["event"] == "cuModuleLoadDataEx")
        .expect("JIT load");
    assert_eq!(jit["entries"], KERNEL_ABI.len());
    let opts = jit["jit_options"].as_array().unwrap();
    let opt = |code: u64| {
        opts.iter().find(|o| o[0] == code).expect("JIT option")[1]
            .as_u64()
            .unwrap()
    };
    assert_eq!(opt(driver::CU_JIT_ERROR_LOG_BUFFER as u64), 0); // pointer written into log buffer
    assert_eq!(opt(driver::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES as u64), 4096);
    assert_eq!(opt(driver::CU_JIT_OPTIMIZATION_LEVEL as u64), 3);
    assert_eq!(opt(driver::CU_JIT_TARGET as u64), 120);
    assert_eq!(opt(driver::CU_JIT_FMA as u64), 0);

    let launch = e
        .iter()
        .find(|e| e["event"] == "cuLaunchKernel")
        .expect("launch");
    assert_eq!(launch["name"], "add_f32");
    assert_eq!(launch["grid"], serde_json::json!([2, 1, 1]));
    assert_eq!(launch["block"], serde_json::json!([256, 1, 1]));
    assert_eq!(launch["sharedMemBytes"], 0);
    assert_eq!(launch["extra_null"], true);
    let params = launch["params"].as_array().unwrap();
    assert_eq!(params[0]["bits"], a.device_ptr());
    assert_eq!(params[1]["bits"], b.device_ptr());
    assert_eq!(params[2]["bits"], out.device_ptr());
    assert_eq!(params[3]["bits"], n as u64);

    let counts = ctx.transfers();
    assert_eq!(counts.h2d, 2);
    assert_eq!(
        counts.d2h, 3,
        "two reference downloads plus one explicit to_host"
    );
    assert_eq!(counts.launches, 1);
    assert!(counts.syncs >= 1);
    assert_eq!(ctx.allocated_bytes(), 3 * n * 4);
    let allocs = e.iter().filter(|e| e["event"] == "cuMemAlloc_v2").count();
    let frees_before = e.iter().filter(|e| e["event"] == "cuMemFree_v2").count();
    drop(out);
    drop(b);
    drop(a);
    assert_eq!(ctx.allocated_bytes(), 0);
    let frees_after = events(&record)
        .iter()
        .filter(|e| e["event"] == "cuMemFree_v2")
        .count();
    assert_eq!(frees_after - frees_before, allocs);

    let api = ctx.driver();
    assert_eq!(
        api.error_name(driver::CUDA_ERROR_NO_DEVICE).as_deref(),
        Some("CUDA_ERROR_NO_DEVICE")
    );
    assert!(
        api.error_string(driver::CUDA_ERROR_NO_DEVICE)
            .unwrap()
            .contains("no CUDA-capable")
    );
    let module_cache_entries = ctx.module_cache.lock().unwrap().len();
    assert_eq!(
        module_cache_entries, 1,
        "module is cached per (ordinal, sm, ptx, mode)"
    );
}

trait DownloadVec {
    fn download_vec(&self) -> Vec<f32>;
}
impl DownloadVec for CudaBuffer {
    fn download_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.len_f32()];
        self.download_f32(&mut out).unwrap();
        out
    }
}

#[test]
fn cublaslt_row_major_to_column_major_descriptors_and_bias() {
    let (_guard, mut_ctx, record) = setup();
    let ctx = Arc::new(CudaContext::init(mut_ctx.driver(), 0, MatmulMode::CublasLt).unwrap());
    drop(mut_ctx);

    let (m, k, n) = (4usize, 6usize, 3usize);
    let a = CudaBuffer::from_f32(&ctx, &f32_data(m * k, 5)).unwrap();
    let b = CudaBuffer::from_f32(&ctx, &f32_data(k * n, 9)).unwrap();
    let c = CudaBuffer::alloc_zeroed(&ctx, m * n * 4).unwrap();
    let av = a.download_vec();
    let bv = b.download_vec();
    let want: Vec<f32> = (0..m * n)
        .map(|i| {
            let (r, col) = (i / n, i % n);
            (0..k).map(|p| av[r * k + p] * bv[p * n + col]).sum()
        })
        .collect();
    gemm::matmul(&ctx, CudaDType::F32, &a, &b, &c, m, k, n).unwrap();
    close(&want, &c.download_vec());

    let e: Vec<_> = events(&record)
        .into_iter()
        .take_while(|x| x["event"] != "cublasLtMatmul")
        .collect();
    let desc_create = e
        .iter()
        .find(|x| x["event"] == "cublasLtMatmulDescCreate")
        .unwrap();
    assert_eq!(desc_create["computeType"], CUBLAS_COMPUTE_32F);
    assert_eq!(desc_create["scaleType"], CUDA_R_32F);
    let attr = |code: i32| {
        e.iter()
            .find(|x| x["event"] == "cublasLtMatmulDescSetAttribute" && x["attr"] == code)
            .unwrap()
    };
    assert_eq!(attr(CUBLASLT_MATMUL_DESC_TRANSA)["value"], CUBLAS_OP_N);
    assert_eq!(attr(CUBLASLT_MATMUL_DESC_TRANSB)["value"], CUBLAS_OP_N);
    assert_eq!(attr(CUBLASLT_MATMUL_DESC_FAST_ACCUM)["value"], 0);
    let layouts: Vec<_> = e
        .iter()
        .filter(|x| x["event"] == "cublasLtMatrixLayoutCreate")
        .collect();
    assert_eq!(
        layouts.len(),
        7,
        "4 heuristic descriptors + 3 matmul descriptors"
    );
    assert_eq!(layouts[0]["rows"], n as u64); // Adesc = Telvax B
    assert_eq!(layouts[0]["cols"], k as u64);
    assert_eq!(layouts[0]["ld"], n as i64);
    assert_eq!(layouts[1]["rows"], k as u64); // Bdesc = Telvax A
    assert_eq!(layouts[1]["cols"], m as u64);
    assert_eq!(layouts[1]["ld"], k as i64);
    assert_eq!(layouts[2]["rows"], n as u64); // Cdesc/Ddesc = Telvax C
    assert_eq!(layouts[2]["cols"], m as u64);
    assert_eq!(layouts[2]["ld"], n as i64);
    let pref = e
        .iter()
        .find(|x| x["event"] == "cublasLtMatmulPreferenceSetAttribute")
        .unwrap();
    assert_eq!(pref["attr"], CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES);
    assert_eq!(pref["value"], DEFAULT_WORKSPACE_BYTES);
    let heur = e
        .iter()
        .find(|x| x["event"] == "cublasLtMatmulAlgoGetHeuristic")
        .unwrap();
    assert_eq!(heur["requestedAlgoCount"], 1);
    let mm = events(&record)
        .into_iter()
        .find(|x| x["event"] == "cublasLtMatmul")
        .unwrap();
    assert_eq!(mm["alpha"], 1.0);
    assert_eq!(mm["beta"], 0.0);
    assert_eq!(mm["A"], b.device_ptr());
    assert_eq!(mm["B"], a.device_ptr());
    assert_eq!(mm["D"], c.device_ptr());
    assert_eq!(mm["workspaceSizeInBytes"], DEFAULT_WORKSPACE_BYTES);
    assert_ne!(mm["workspace"], 0);
    assert_eq!(
        mm["stream"], 0x0000_0000_0000_e001u64,
        "cuBLASLt uses our CUstream"
    );

    // Bias epilogue uses a device-resident bias CUdeviceptr.
    let bias = CudaBuffer::from_f32(&ctx, &vec![1.0f32; n]).unwrap();
    let algo = gemm::cublaslt_gemm(
        &ctx,
        CudaDType::F32,
        a.device_ptr(),
        b.device_ptr(),
        c.device_ptr(),
        m,
        n,
        k,
        GemmEpilogue {
            kind: CUBLASLT_EPILOGUE_BIAS,
            bias_ptr: Some(bias.device_ptr()),
        },
        None,
    )
    .unwrap();
    assert_ne!(algo.data[0], 0);
    let e = events(&record);
    let mm = e
        .iter()
        .rev()
        .find(|x| {
            x["event"] == "cublasLtMatmulDescSetAttribute"
                && x["attr"] == CUBLASLT_MATMUL_DESC_EPILOGUE
        })
        .unwrap();
    assert_eq!(mm["value"], CUBLASLT_EPILOGUE_BIAS);
    let bp = e
        .iter()
        .rev()
        .find(|x| {
            x["event"] == "cublasLtMatmulDescSetAttribute"
                && x["attr"] == CUBLASLT_MATMUL_DESC_BIAS_POINTER
        })
        .unwrap();
    assert_eq!(bp["value"], bias.device_ptr());
    let biased: Vec<f32> = want.iter().map(|v| v + 1.0).collect();
    close(&biased, &c.download_vec());
}

fn cancellation(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match i % 4 {
            0 => 1.0e16,
            1 => 1.0,
            2 => -1.0,
            _ => -1.0e16,
        })
        .collect()
}

#[test]
fn deterministic_partial_combine_is_bit_identical_to_accum_contract() {
    let (_guard, ctx, _record) = setup();
    let out = Arc::new(CudaBuffer::alloc_zeroed(&ctx, 4).unwrap());
    let before = ctx.transfers();
    for n in [4, 127, 128, 129, 255, 256, 257, 383, 384, 513, 4096] {
        let v = cancellation(n);
        let a = CudaBuffer::from_f32(&ctx, &v).unwrap();
        let ones = CudaBuffer::from_f32(&ctx, &vec![1.0f32; n]).unwrap();
        let want = combine_f32(&partial_sum_f32(&v), n, false);
        let want_mean = want / n as f32;
        let want_dot = combine_f32(&partial_dot_f32(&v, &vec![1.0; n]), n, false);

        gemm::reduce_sum(&ctx, &a, &out, n, false).unwrap();
        let mut got = [0.0f32; 1];
        out.download_f32(&mut got).unwrap();
        assert_eq!(
            got[0].to_bits(),
            want.to_bits(),
            "sum n={n}: {} vs {}",
            got[0],
            want
        );

        gemm::reduce_sum(&ctx, &a, &out, n, true).unwrap();
        out.download_f32(&mut got).unwrap();
        assert_eq!(got[0].to_bits(), want_mean.to_bits(), "mean n={n}");

        gemm::reduce_dot(&ctx, &a, &ones, &out, n).unwrap();
        out.download_f32(&mut got).unwrap();
        assert_eq!(got[0].to_bits(), want_dot.to_bits(), "dot n={n}");

        let m = CudaBuffer::alloc_zeroed(&ctx, n * 4).unwrap();
        gemm::matmul(&ctx, CudaDType::F32, &a, &ones, &m, 1, n, 1).unwrap();
        let mut row = vec![0.0f32; n];
        m.download_f32(&mut row).unwrap();
        assert_eq!(row[0].to_bits(), want.to_bits(), "matmul n={n}");
        assert_eq!(num_partials(n), partial_sum_f32(&v).len());
    }
    let after = ctx.transfers();
    assert_eq!(after.d2h - before.d2h, 4 * 11, "only explicit downloads");
    assert_eq!(after.h2d - before.h2d, 2 * 11, "only explicit uploads");
}

#[test]
fn half_and_bf16_kernel_abi_and_rounding() {
    let (_guard, ctx, record) = setup();
    let n = 64usize;
    for (dtype, suffix) in [(CudaDType::F16, "f16"), (CudaDType::BF16, "bf16")] {
        let x: Vec<f32> = f32_data(n, 3);
        let y: Vec<f32> = f32_data(n, 17);
        let a = CudaBuffer::alloc_zeroed(&ctx, n * dtype.bytes()).unwrap();
        let b = CudaBuffer::alloc_zeroed(&ctx, n * dtype.bytes()).unwrap();
        let out = CudaBuffer::alloc_zeroed(&ctx, n * dtype.bytes()).unwrap();
        let enc = |v: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::new();
            for x in v {
                let bits = if suffix == "f16" {
                    half::f16::from_f32(*x).to_bits()
                } else {
                    half::bf16::from_f32(*x).to_bits()
                };
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            bytes
        };
        let dec = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    if suffix == "f16" {
                        half::f16::from_bits(bits).to_f32()
                    } else {
                        half::bf16::from_bits(bits).to_f32()
                    }
                })
                .collect()
        };
        a.upload_bytes(&enc(&x)).unwrap();
        b.upload_bytes(&enc(&y)).unwrap();
        gemm::elementwise(&ctx, "add", dtype, &a, Some(&b), &out, n, 0.0).unwrap();
        let mut raw = vec![0u8; n * 2];
        out.download_bytes(&mut raw).unwrap();
        let got = dec(&raw);
        let want: Vec<f32> = x
            .iter()
            .zip(&y)
            .map(|(a, b)| {
                let (xa, yb) = if suffix == "f16" {
                    (
                        half::f16::from_f32(*a).to_f32(),
                        half::f16::from_f32(*b).to_f32(),
                    )
                } else {
                    (
                        half::bf16::from_f32(*a).to_f32(),
                        half::bf16::from_f32(*b).to_f32(),
                    )
                };
                let s = xa + yb;
                if suffix == "f16" {
                    half::f16::from_f32(s).to_f32()
                } else {
                    half::bf16::from_f32(s).to_f32()
                }
            })
            .collect();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.to_bits(), w.to_bits(), "{suffix}: {g} vs {w}");
        }
    }
    for sig in KERNEL_ABI {
        assert!(
            EMBEDDED_PTX.contains(&format!(".visible .entry {}(", sig.name)),
            "{}",
            sig.name
        );
    }
    assert!(!EMBEDDED_PTX.contains("atom.global.add.f32"));
    assert!(!EMBEDDED_PTX.contains("fma.rn.f32"));
    assert!(
        events(&record)
            .iter()
            .any(|e| e["event"] == "cuModuleGetFunction")
    );
}
