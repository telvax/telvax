//! PTX launches and cuBLASLt GEMM mapping (RFC 0049 sections 3-4).

use std::ffi::c_int;
use std::sync::Arc;

use super::blas::{
    BlasApi, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_STATUS_SUCCESS, CUBLASLT_EPILOGUE_BIAS,
    CUBLASLT_MATMUL_DESC_BIAS_POINTER, CUBLASLT_MATMUL_DESC_EPILOGUE,
    CUBLASLT_MATMUL_DESC_FAST_ACCUM, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, CUDA_R_32F,
    CublasLtMatmulAlgo, CublasLtMatmulDesc_t, CublasLtMatmulHeuristicResult,
    CublasLtMatrixLayout_t,
};
use super::context::{CudaBuffer, CudaContext, CudaDType, GemmEpilogue, GemmKey};
use super::driver::CudaError;
use super::launch::{
    BLOCK, KernelParam, REDUCE_BLOCK, grid_for_elementwise, grid_for_partials, num_partials,
};

/// Launches one elementwise PTX kernel on `CudaBuffer`s, with no host copies.
pub fn elementwise(
    ctx: &Arc<CudaContext>,
    op: &str,
    dtype: CudaDType,
    a: &CudaBuffer,
    b: Option<&CudaBuffer>,
    out: &CudaBuffer,
    n: usize,
    scalar: f32,
) -> Result<(), CudaError> {
    let suffix = dtype.kernel_suffix();
    let name = if matches!(
        op,
        "add" | "sub" | "mul" | "div" | "scale" | "relu" | "sigmoid"
    ) {
        format!("{op}_{suffix}")
    } else {
        return Err(CudaError::new(format!(
            "cuda: no PTX kernel for elementwise op `{op}`"
        )));
    };
    let grid = grid_for_elementwise(n);
    let block = (BLOCK, 1, 1);
    let a = KernelParam::U64(a.device_ptr());
    let o = KernelParam::U64(out.device_ptr());
    let nn = KernelParam::I32(n as i32);
    let params = match op {
        "add" | "sub" | "mul" | "div" => vec![
            a,
            KernelParam::U64(
                b.ok_or_else(|| CudaError::new("cuda: binary op needs b"))?
                    .device_ptr(),
            ),
            o,
            nn,
        ],
        "scale" => vec![a, o, nn, KernelParam::F32(scalar)],
        _ => vec![a, o, nn],
    };
    ctx.launch(&name, &params, (grid, 1, 1), block)
}

/// Row-major `[m, k] x [k, n] -> [m, n]` using the declared GEMM mode.
pub fn matmul(
    ctx: &Arc<CudaContext>,
    dtype: CudaDType,
    a: &CudaBuffer,
    b: &CudaBuffer,
    out: &CudaBuffer,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), CudaError> {
    if ctx.matmul_mode() == super::context::MatmulMode::Deterministic {
        let name = format!("matmul_{}", dtype.kernel_suffix());
        let total = m * n;
        return ctx.launch(
            &name,
            &[
                KernelParam::U64(a.device_ptr()),
                KernelParam::U64(b.device_ptr()),
                KernelParam::U64(out.device_ptr()),
                KernelParam::I32(m as i32),
                KernelParam::I32(k as i32),
                KernelParam::I32(n as i32),
            ],
            (grid_for_elementwise(total), 1, 1),
            (BLOCK, 1, 1),
        );
    }
    let algo = cublaslt_gemm(
        ctx,
        dtype,
        a.device_ptr(),
        b.device_ptr(),
        out.device_ptr(),
        m,
        n,
        k,
        GemmEpilogue::default(),
        None,
    )?;
    let _ = algo;
    Ok(())
}

/// `partial_sum_f32` + `combine_f32`: deterministic pairwise-128 reduction into `out` (4 bytes).
pub fn reduce_sum(
    ctx: &Arc<CudaContext>,
    a: &CudaBuffer,
    out: &CudaBuffer,
    n: usize,
    mean: bool,
) -> Result<(), CudaError> {
    let num_partials = num_partials(n);
    let partials = CudaBuffer::alloc_zeroed(ctx, num_partials * 4)?;
    ctx.launch(
        "partial_sum_f32",
        &[
            KernelParam::U64(a.device_ptr()),
            KernelParam::U64(partials.device_ptr()),
            KernelParam::I32(n as i32),
        ],
        (grid_for_partials(n), 1, 1),
        (REDUCE_BLOCK, 1, 1),
    )?;
    ctx.launch(
        "combine_f32",
        &[
            KernelParam::U64(partials.device_ptr()),
            KernelParam::U64(out.device_ptr()),
            KernelParam::I32(num_partials as i32),
            KernelParam::I32(n as i32),
            KernelParam::I32(i32::from(mean)),
        ],
        (1, 1, 1),
        (1, 1, 1),
    )
}

/// `partial_dot_f32` + `combine_f32`: deterministic pairwise-128 dot into `out` (4 bytes).
pub fn reduce_dot(
    ctx: &Arc<CudaContext>,
    a: &CudaBuffer,
    b: &CudaBuffer,
    out: &CudaBuffer,
    n: usize,
) -> Result<(), CudaError> {
    let num_partials = num_partials(n);
    let partials = CudaBuffer::alloc_zeroed(ctx, num_partials * 4)?;
    ctx.launch(
        "partial_dot_f32",
        &[
            KernelParam::U64(a.device_ptr()),
            KernelParam::U64(b.device_ptr()),
            KernelParam::U64(partials.device_ptr()),
            KernelParam::I32(n as i32),
        ],
        (grid_for_partials(n), 1, 1),
        (REDUCE_BLOCK, 1, 1),
    )?;
    ctx.launch(
        "combine_f32",
        &[
            KernelParam::U64(partials.device_ptr()),
            KernelParam::U64(out.device_ptr()),
            KernelParam::I32(num_partials as i32),
            KernelParam::I32(n as i32),
            KernelParam::I32(0),
        ],
        (1, 1, 1),
        (1, 1, 1),
    )
}

pub fn softmax(
    ctx: &Arc<CudaContext>,
    a: &CudaBuffer,
    out: &CudaBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    ctx.launch(
        "softmax_f32",
        &[
            KernelParam::U64(a.device_ptr()),
            KernelParam::U64(out.device_ptr()),
            KernelParam::I32(rows as i32),
            KernelParam::I32(cols as i32),
        ],
        ((rows as u32).div_ceil(REDUCE_BLOCK), 1, 1),
        (REDUCE_BLOCK, 1, 1),
    )
}

/// Device-resident AdamW update, one kernel, zero host transfers.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step(
    ctx: &Arc<CudaContext>,
    p: &CudaBuffer,
    g: &CudaBuffer,
    m: &CudaBuffer,
    v: &CudaBuffer,
    out_p: &CudaBuffer,
    out_m: &CudaBuffer,
    out_v: &CudaBuffer,
    n: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    c1: f32,
    c2: f32,
) -> Result<(), CudaError> {
    ctx.launch(
        "adamw_f32",
        &[
            KernelParam::U64(p.device_ptr()),
            KernelParam::U64(g.device_ptr()),
            KernelParam::U64(m.device_ptr()),
            KernelParam::U64(v.device_ptr()),
            KernelParam::U64(out_p.device_ptr()),
            KernelParam::U64(out_m.device_ptr()),
            KernelParam::U64(out_v.device_ptr()),
            KernelParam::I32(n as i32),
            KernelParam::F32(lr),
            KernelParam::F32(beta1),
            KernelParam::F32(beta2),
            KernelParam::F32(eps),
            KernelParam::F32(wd),
            KernelParam::F32(c1),
            KernelParam::F32(c2),
        ],
        (grid_for_elementwise(n), 1, 1),
        (BLOCK, 1, 1),
    )
}

/// Row-major `C[M,N] = A[M,K] @ B[K,N]` mapped onto column-major cuBLASLt descriptors without
/// transposes or copies:
///
/// * `Adesc` (left operand = Telvax `B`): rows=N, cols=K, ld=N
/// * `Bdesc` (right operand = Telvax `A`): rows=K, cols=M, ld=K
/// * `Cdesc`/`Ddesc` (Telvax `C`): rows=N, cols=M, ld=N
/// * `opA = opB = CUBLAS_OP_N`, `FAST_ACCUM = 0`, `CUBLAS_COMPUTE_32F`, `alpha=1`, `beta=0`
///
/// `batch` is `(batch_count, a_stride, b_stride)`; `c` uses `a_stride` as its batch stride.
/// Returns the cached heuristic algorithm.
#[allow(clippy::too_many_arguments)]
pub fn cublaslt_gemm(
    ctx: &Arc<CudaContext>,
    dtype: CudaDType,
    a: u64,
    b: u64,
    c: u64,
    m: usize,
    n: usize,
    k: usize,
    epilogue: GemmEpilogue,
    batch: Option<(i32, i64, i64)>,
) -> Result<CublasLtMatmulAlgo, CudaError> {
    let api = ctx.blas()?;
    let handle = ctx.blas_handle()?;
    let compute_type = CUBLAS_COMPUTE_32F;
    let data_type = dtype.cuda_data_type();
    let (batch_count, a_stride, b_stride) = batch.unwrap_or((1, 0, 0));
    let key = GemmKey {
        sm: ctx.sm(),
        dtype: data_type,
        m: m as u64,
        n: n as u64,
        k: k as u64,
        batch: batch_count,
        epilogue: epilogue.kind,
    };
    if let Some(h) = ctx.heuristic(key) {
        let (workspace, ws_bytes) = ctx.workspace()?;
        let status = run_matmul(
            ctx,
            api,
            handle,
            data_type,
            compute_type,
            a,
            b,
            c,
            m,
            n,
            k,
            epilogue,
            batch_count,
            a_stride,
            b_stride,
            &h.algo,
            workspace,
            ws_bytes,
        )?;
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(
                status,
                &format!(
                    "cublasLtMatmul failed for {} [{m},{k}] x [{k},{n}] on sm_{}",
                    dtype.name(),
                    ctx.sm()
                ),
            ));
        }
        return Ok(h.algo);
    }

    ctx.push_current()?;
    let result = (|| -> Result<(CublasLtMatmulHeuristicResult, CublasLtMatmulAlgo), CudaError> {
        let mut desc: CublasLtMatmulDesc_t = CublasLtMatmulDesc_t::default();
        let status = unsafe { (api.cublasLtMatmulDescCreate)(&mut desc, compute_type, CUDA_R_32F) };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(status, "cublasLtMatmulDescCreate"));
        }
        let op: c_int = CUBLAS_OP_N;
        for attr in [CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB] {
            let status = unsafe {
                (api.cublasLtMatmulDescSetAttribute)(desc, attr, (&op as *const c_int).cast(), 4)
            };
            if status != CUBLAS_STATUS_SUCCESS {
                return Err(api.status_error(status, "cublasLtMatmulDescSetAttribute"));
            }
        }
        let fast_accum: c_int = 0;
        let status = unsafe {
            (api.cublasLtMatmulDescSetAttribute)(
                desc,
                CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                (&fast_accum as *const c_int).cast(),
                4,
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(status, "cublasLtMatmulDescSetAttribute(FAST_ACCUM)"));
        }
        if epilogue.kind != super::blas::CUBLASLT_EPILOGUE_DEFAULT {
            let status = unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    desc,
                    CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&epilogue.kind as *const u32).cast(),
                    4,
                )
            };
            if status != CUBLAS_STATUS_SUCCESS {
                return Err(api.status_error(status, "cublasLtMatmulDescSetAttribute(EPILOGUE)"));
            }
            if epilogue.kind & CUBLASLT_EPILOGUE_BIAS != 0 {
                let bias = epilogue.bias_ptr.ok_or_else(|| {
                    CudaError::new("cuda: cuBLASLt bias epilogue needs a device bias pointer")
                })?;
                let status = unsafe {
                    (api.cublasLtMatmulDescSetAttribute)(
                        desc,
                        CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                        (&bias as *const u64).cast(),
                        8,
                    )
                };
                if status != CUBLAS_STATUS_SUCCESS {
                    return Err(
                        api.status_error(status, "cublasLtMatmulDescSetAttribute(BIAS_POINTER)")
                    );
                }
            }
        }
        // Column-major descriptors for the row-major product.
        let layouts = [
            (n as u64, k as u64, n as i64, a_stride), // Adesc = Telvax B
            (k as u64, m as u64, k as i64, b_stride), // Bdesc = Telvax A
            (n as u64, m as u64, n as i64, a_stride), // Cdesc = Telvax C
            (n as u64, m as u64, n as i64, a_stride), // Ddesc = Telvax C
        ];
        let mut descs = Vec::with_capacity(4);
        for (rows, cols, ld, stride) in layouts {
            let mut layout: CublasLtMatrixLayout_t = CublasLtMatrixLayout_t::default();
            let status =
                unsafe { (api.cublasLtMatrixLayoutCreate)(&mut layout, data_type, rows, cols, ld) };
            if status != CUBLAS_STATUS_SUCCESS {
                return Err(api.status_error(status, "cublasLtMatrixLayoutCreate"));
            }
            if batch_count > 1 {
                let status = unsafe {
                    (api.cublasLtMatrixLayoutSetAttribute)(
                        layout,
                        CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                        (&batch_count as *const c_int).cast(),
                        4,
                    )
                };
                if status != CUBLAS_STATUS_SUCCESS {
                    return Err(
                        api.status_error(status, "cublasLtMatrixLayoutSetAttribute(BATCH_COUNT)")
                    );
                }
                let status = unsafe {
                    (api.cublasLtMatrixLayoutSetAttribute)(
                        layout,
                        CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        (&stride as *const i64).cast(),
                        8,
                    )
                };
                if status != CUBLAS_STATUS_SUCCESS {
                    return Err(api.status_error(
                        status,
                        "cublasLtMatrixLayoutSetAttribute(STRIDED_BATCH_OFFSET)",
                    ));
                }
            }
            descs.push(layout);
        }
        let pref = ctx.preference(api)?;
        let mut results = [CublasLtMatmulHeuristicResult::default(); 1];
        let mut returned: c_int = 0;
        let status = unsafe {
            (api.cublasLtMatmulAlgoGetHeuristic)(
                handle,
                desc,
                descs[0],
                descs[1],
                descs[2],
                descs[3],
                pref,
                1,
                results.as_mut_ptr(),
                &mut returned,
            )
        };
        unsafe { (api.cublasLtMatmulPreferenceDestroy)(pref) };
        if status != CUBLAS_STATUS_SUCCESS
            || returned < 1
            || results[0].state != CUBLAS_STATUS_SUCCESS
        {
            return Err(api.status_error(
                if status == CUBLAS_STATUS_SUCCESS {
                    results[0].state
                } else {
                    status
                },
                &format!(
                    "cublasLtMatmulAlgoGetHeuristic failed for {} [{m},{k}] x [{k},{n}] on sm_{}",
                    dtype.name(),
                    ctx.sm()
                ),
            ));
        }
        let (workspace, ws_bytes) = ctx.workspace()?;
        let needed = results[0].workspace_size;
        if needed > ws_bytes {
            return Err(CudaError::new(format!(
                "cuda: cuBLASLt needs a {needed}-byte workspace, context has {ws_bytes}"
            )));
        }
        ctx.cache_heuristic(key, results[0]);
        let status = run_matmul(
            ctx,
            api,
            handle,
            data_type,
            compute_type,
            a,
            b,
            c,
            m,
            n,
            k,
            epilogue,
            batch_count,
            a_stride,
            b_stride,
            &results[0].algo,
            workspace,
            ws_bytes,
        )?;
        for d in descs {
            unsafe { (api.cublasLtMatrixLayoutDestroy)(d) };
        }
        unsafe { (api.cublasLtMatmulDescDestroy)(desc) };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(
                status,
                &format!(
                    "cublasLtMatmul failed for {} [{m},{k}] x [{k},{n}] on sm_{}",
                    dtype.name(),
                    ctx.sm()
                ),
            ));
        }
        Ok((results[0], results[0].algo))
    })();
    let _ = ctx.pop_current();
    result.map(|(_, algo)| algo)
}

#[allow(clippy::too_many_arguments)]
fn run_matmul(
    ctx: &Arc<CudaContext>,
    api: &'static BlasApi,
    handle: super::blas::cublasLtHandle_t,
    data_type: c_int,
    compute_type: c_int,
    a: u64,
    b: u64,
    c: u64,
    m: usize,
    n: usize,
    k: usize,
    epilogue: GemmEpilogue,
    batch_count: i32,
    a_stride: i64,
    b_stride: i64,
    algo: &CublasLtMatmulAlgo,
    workspace: u64,
    ws_bytes: usize,
) -> Result<c_int, CudaError> {
    let mut desc = CublasLtMatmulDesc_t::default();
    let status = unsafe { (api.cublasLtMatmulDescCreate)(&mut desc, compute_type, CUDA_R_32F) };
    if status != CUBLAS_STATUS_SUCCESS {
        return Err(api.status_error(status, "cublasLtMatmulDescCreate"));
    }
    let op: c_int = CUBLAS_OP_N;
    for attr in [CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB] {
        let status = unsafe {
            (api.cublasLtMatmulDescSetAttribute)(desc, attr, (&op as *const c_int).cast(), 4)
        };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(status, "cublasLtMatmulDescSetAttribute"));
        }
    }
    let fast_accum: c_int = 0;
    unsafe {
        (api.cublasLtMatmulDescSetAttribute)(
            desc,
            CUBLASLT_MATMUL_DESC_FAST_ACCUM,
            (&fast_accum as *const c_int).cast(),
            4,
        );
    }
    if epilogue.kind != super::blas::CUBLASLT_EPILOGUE_DEFAULT {
        unsafe {
            (api.cublasLtMatmulDescSetAttribute)(
                desc,
                CUBLASLT_MATMUL_DESC_EPILOGUE,
                (&epilogue.kind as *const u32).cast(),
                4,
            );
        }
        if let Some(bias) = epilogue.bias_ptr {
            unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    desc,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&bias as *const u64).cast(),
                    8,
                );
            }
        }
    }
    let layouts = [
        (n as u64, k as u64, n as i64, a_stride),
        (k as u64, m as u64, k as i64, b_stride),
        (n as u64, m as u64, n as i64, a_stride),
    ];
    let mut descs = Vec::with_capacity(3);
    for (rows, cols, ld, stride) in layouts {
        let mut layout = CublasLtMatrixLayout_t::default();
        let status =
            unsafe { (api.cublasLtMatrixLayoutCreate)(&mut layout, data_type, rows, cols, ld) };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(api.status_error(status, "cublasLtMatrixLayoutCreate"));
        }
        if batch_count > 1 {
            unsafe {
                (api.cublasLtMatrixLayoutSetAttribute)(
                    layout,
                    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                    (&batch_count as *const c_int).cast(),
                    4,
                );
                (api.cublasLtMatrixLayoutSetAttribute)(
                    layout,
                    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                    (&stride as *const i64).cast(),
                    8,
                );
            }
        }
        descs.push(layout);
    }
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    ctx.set_current()?;
    let status = unsafe {
        (api.cublasLtMatmul)(
            handle,
            desc,
            (&alpha as *const f32).cast(),
            // Row-major C = A @ B maps to column-major D = A_col @ B_col with
            // A_col = Telvax B (N x K) and B_col = Telvax A (K x M).
            b as *const std::ffi::c_void,
            descs[0],
            a as *const std::ffi::c_void,
            descs[1],
            (&beta as *const f32).cast(),
            c as *const std::ffi::c_void,
            descs[2],
            c as *mut std::ffi::c_void,
            descs[2],
            algo as *const CublasLtMatmulAlgo,
            workspace as *mut std::ffi::c_void,
            ws_bytes,
            ctx.stream,
        )
    };
    for d in descs {
        unsafe { (api.cublasLtMatrixLayoutDestroy)(d) };
    }
    unsafe { (api.cublasLtMatmulDescDestroy)(desc) };
    if status == CUBLAS_STATUS_SUCCESS {
        ctx.record_launch();
    }
    Ok(status)
}
