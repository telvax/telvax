//! PTX kernels for the `std.tensor` operations, built as LLVM IR for the `nvptx64` target and
//! compiled by LLVM's NVPTX backend. Reductions and `matmul` implement the exact pairwise-128
//! accumulation contract of `runtime/src/accum.rs`: no global atomics, no fast-math, no FMA
//! contraction. The kernels are meant to be launched through the CUDA driver API
//! (`cuModuleLoadDataEx` + `cuLaunchKernel`, RFC 0049).

use inkwell::OptimizationLevel;
use inkwell::context::Context;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::targets::{
    CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetTriple,
};

/// PTX text plus the entry points it contains.
#[derive(Debug)]
pub struct Ptx {
    pub text: String,
    pub kernels: Vec<String>,
    /// Operations used by the program that have no kernel.
    pub unsupported: Vec<String>,
}

const PRELUDE: &str = r#"target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare float @llvm.nvvm.ex2.approx.f(float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.sqrt.f32(float)

; Exact `combine` tree of runtime/src/accum.rs: halving left-to-right, odd tail last,
; applied in place on a caller-owned array of floats. No fast-math, no FMA contraction,
; no dynamic alloca (PTX ISA 7.0 compatible).
define internal float @telvax_combine_array(ptr %vals, i32 %len) {
entry:
  br label %loop
loop:
  %n = phi i32 [ %len, %entry ], [ %half, %next ]
  %half = udiv i32 %n, 2
  %rem = srem i32 %n, 2
  %one = icmp sle i32 %n, 1
  br i1 %one, label %final, label %body
body:
  %j = phi i32 [ 0, %loop ], [ %jn, %save ]
  %i0 = mul i32 %j, 2
  %i1 = add i32 %i0, 1
  %p0 = getelementptr float, ptr %vals, i32 %i0
  %v0 = load float, ptr %p0
  %has1 = icmp slt i32 %i1, %n
  br i1 %has1, label %pair, label %tail
pair:
  %p1 = getelementptr float, ptr %vals, i32 %i1
  %v1 = load float, ptr %p1
  %sum = fadd float %v0, %v1
  br label %save
tail:
  br label %save
save:
  %val = phi float [ %sum, %pair ], [ %v0, %tail ]
  %po = getelementptr float, ptr %vals, i32 %j
  store float %val, ptr %po
  %jn = add i32 %j, 1
  %more = icmp slt i32 %jn, %half
  br i1 %more, label %body, label %step
step:
  %isodd = icmp eq i32 %rem, 1
  br i1 %isodd, label %copytail, label %next
copytail:
  %last = sub i32 %n, 1
  %pl = getelementptr float, ptr %vals, i32 %last
  %vl = load float, ptr %pl
  %pto = getelementptr float, ptr %vals, i32 %half
  store float %vl, ptr %pto
  br label %next
next:
  br label %loop
final:
  %res = load float, ptr %vals
  ret float %res
}
"#;

/// `%i` = global thread index, then a bounds check against `%n`.
fn header(name: &str, params: &str, n: &str) -> String {
    format!(
        "define ptx_kernel void @{name}({params}) {{
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %cta = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %dim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %base = mul i32 %cta, %dim
  %i = add i32 %base, %tid
  %ok = icmp slt i32 %i, {n}
  br i1 %ok, label %body, label %done
"
    )
}

const FOOTER: &str = "done:\n  ret void\n}\n";

fn storage(suffix: &str) -> &'static str {
    match suffix {
        "f32" => "float",
        "f16" => "half",
        "bf16" => "bfloat",
        _ => unreachable!("unknown storage suffix"),
    }
}

fn load_as_f32(suffix: &str, ptr: &str, var: &str) -> String {
    let ty = storage(suffix);
    if suffix == "f32" {
        format!("  %{var} = load float, ptr addrspace(1) %{ptr}\n")
    } else {
        format!(
            "  %raw_{var} = load {ty}, ptr addrspace(1) %{ptr}\n  %{var} = fpext {ty} %raw_{var} to float\n"
        )
    }
}

fn store_from_f32(suffix: &str, ptr: &str, val: &str) -> String {
    let ty = storage(suffix);
    if suffix == "f32" {
        format!("  store float %{val}, ptr addrspace(1) %{ptr}\n")
    } else {
        format!(
            "  %rnd_{val} = fptrunc float %{val} to {ty}\n  store {ty} %rnd_{val}, ptr addrspace(1) %{ptr}\n"
        )
    }
}

fn binary(name: &str, op: &str, suffix: &str) -> String {
    let ty = storage(suffix);
    header(
        &format!("{name}_{suffix}"),
        &format!("ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out, i32 %n"),
        "%n",
    ) + &format!(
        "body:
  %pa = getelementptr {ty}, ptr addrspace(1) %a, i32 %i
  %pb = getelementptr {ty}, ptr addrspace(1) %b, i32 %i
  %po = getelementptr {ty}, ptr addrspace(1) %out, i32 %i
{}
{}  %r = {op} float %x, %y
{}
  br label %done
",
        load_as_f32(suffix, "pa", "x"),
        load_as_f32(suffix, "pb", "y"),
        store_from_f32(suffix, "po", "r")
    ) + FOOTER
}

fn unary(name: &str, suffix: &str, extra: &str, params: &str, compute: &str) -> String {
    let ty = storage(suffix);
    header(
        &format!("{name}_{suffix}"),
        &format!("ptr addrspace(1) %a, ptr addrspace(1) %out, i32 %n{extra}{params}"),
        "%n",
    ) + &format!(
        "body:
  %pa = getelementptr {ty}, ptr addrspace(1) %a, i32 %i
  %po = getelementptr {ty}, ptr addrspace(1) %out, i32 %i
{}
{}
{}
  br label %done
",
        load_as_f32(suffix, "pa", "x"),
        compute,
        store_from_f32(suffix, "po", "r")
    ) + FOOTER
}

/// Pairwise-128 accumulation over K in ascending order, then the exact `combine` tree.
/// Block totals live in fixed-size stack arrays (256 blocks per chunk, up to 256 chunks),
/// avoiding dynamic alloca under PTX ISA 7.0.
fn matmul(suffix: &str) -> String {
    let ty = storage(suffix);
    header(
        &format!("matmul_{suffix}"),
        "ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out, i32 %m, i32 %k, i32 %n",
        "%total",
    )
    .replace("  %ok = ", "  %total = mul i32 %m, %n\n  %ok = ")
        + &format!(
            "body:
  %row = sdiv i32 %i, %n
  %col = srem i32 %i, %n
  %arow = mul i32 %row, %k
  %kr = add i32 %k, 127
  %nblocks = udiv i32 %kr, 128
  %totals = alloca float, i32 256
  %merged = alloca float, i32 256
  %nchunks = udiv i32 %nblocks, 256
  %crem = srem i32 %nblocks, 256
  %chunks0 = add i32 %nchunks, 1
  %hasrem = icmp ne i32 %crem, 0
  %chunks = select i1 %hasrem, i32 %chunks0, i32 %nchunks
  br label %chunk
chunk:
  %cidx = phi i32 [ 0, %body ], [ %cnext, %cstep ]
  %cstart = mul i32 %cidx, 256
  %crest = sub i32 %nblocks, %cstart
  %clt = icmp slt i32 %crest, 256
  %csize = select i1 %clt, i32 %crest, i32 256
  br label %blk
blk:
  %bidx = phi i32 [ 0, %chunk ], [ %bnext, %bstore ]
  %bglob = add i32 %cstart, %bidx
  %bbase = mul i32 %bglob, 128
  br label %kloop
kloop:
  %j = phi i32 [ 0, %blk ], [ %jn, %kcont ]
  %acc = phi float [ 0.0, %blk ], [ %accn, %kcont ]
  %idx = add i32 %bbase, %j
  %valid = icmp slt i32 %idx, %k
  br i1 %valid, label %kbody, label %kcont
kbody:
  %ai = add i32 %arow, %idx
  %bi = mul i32 %idx, %n
  %bj = add i32 %bi, %col
  %pa = getelementptr {ty}, ptr addrspace(1) %a, i32 %ai
  %pb = getelementptr {ty}, ptr addrspace(1) %b, i32 %bj
{la}
{lb}
  %prod = fmul float %x, %y
  %new = fadd float %acc, %prod
  br label %kcont
kcont:
  %accn = phi float [ %acc, %kloop ], [ %new, %kbody ]
  %jn = add i32 %j, 1
  %kmore = icmp slt i32 %jn, 128
  br i1 %kmore, label %kloop, label %bstore
bstore:
  %slot = getelementptr float, ptr %totals, i32 %bidx
  store float %accn, ptr %slot
  %bnext = add i32 %bidx, 1
  %bmore = icmp slt i32 %bnext, %csize
  br i1 %bmore, label %blk, label %combine
combine:
  %ctot = call float @telvax_combine_array(ptr %totals, i32 %csize)
  %mslot = getelementptr float, ptr %merged, i32 %cidx
  store float %ctot, ptr %mslot
  %cnext = add i32 %cidx, 1
  %cmore = icmp slt i32 %cnext, %chunks
  br i1 %cmore, label %cstep, label %final
cstep:
  br label %chunk
final:
  %tot = call float @telvax_combine_array(ptr %merged, i32 %chunks)
  %po = getelementptr {ty}, ptr addrspace(1) %out, i32 %i
{store}
  br label %done
",
            la = load_as_f32(suffix, "pa", "x"),
            lb = load_as_f32(suffix, "pb", "y"),
            store = store_from_f32(suffix, "po", "tot")
        )
        + FOOTER
}

fn softmax() -> String {
    // One thread per row: max, exp(x - max) and the normalising sum.
    header(
        "softmax_f32",
        "ptr addrspace(1) %a, ptr addrspace(1) %out, i32 %rows, i32 %cols",
        "%rows",
    ) + "body:
  %off = mul i32 %i, %cols
  br label %maxloop
maxloop:
  %mj = phi i32 [ 0, %body ], [ %mjn, %maxloop ]
  %mx = phi float [ 0xFFF0000000000000, %body ], [ %mxn, %maxloop ]
  %mi = add i32 %off, %mj
  %mp = getelementptr float, ptr addrspace(1) %a, i32 %mi
  %mv = load float, ptr addrspace(1) %mp
  %mxn = call float @llvm.maxnum.f32(float %mx, float %mv)
  %mjn = add i32 %mj, 1
  %mmore = icmp slt i32 %mjn, %cols
  br i1 %mmore, label %maxloop, label %sumloop
sumloop:
  %sj = phi i32 [ 0, %maxloop ], [ %sjn, %sumloop ]
  %sa = phi float [ 0.0, %maxloop ], [ %san, %sumloop ]
  %si = add i32 %off, %sj
  %sp = getelementptr float, ptr addrspace(1) %a, i32 %si
  %sv = load float, ptr addrspace(1) %sp
  %sd = fsub float %sv, %mxn
  %sl = fmul float %sd, 0x3FF7154760000000
  %se = call float @llvm.nvvm.ex2.approx.f(float %sl)
  %op = getelementptr float, ptr addrspace(1) %out, i32 %si
  store float %se, ptr addrspace(1) %op
  %san = fadd float %sa, %se
  %sjn = add i32 %sj, 1
  %smore = icmp slt i32 %sjn, %cols
  br i1 %smore, label %sumloop, label %normloop
normloop:
  %nj = phi i32 [ 0, %sumloop ], [ %njn, %normloop ]
  %ni = add i32 %off, %nj
  %np = getelementptr float, ptr addrspace(1) %out, i32 %ni
  %nv = load float, ptr addrspace(1) %np
  %nr = fdiv float %nv, %san
  store float %nr, ptr addrspace(1) %np
  %njn = add i32 %nj, 1
  %nmore = icmp slt i32 %njn, %cols
  br i1 %nmore, label %normloop, label %done
" + FOOTER
}

/// One thread per contiguous 128-value block; grid = ceil(n / 16384), block = 128.
/// No global atomics: each thread writes one partial sum in ascending index order.
fn partial_sum() -> String {
    "define ptx_kernel void @partial_sum_f32(ptr addrspace(1) %a, ptr addrspace(1) %partials, i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %cta = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %b = mul i32 %cta, 128
  %bidx = add i32 %b, %tid
  %base = mul i32 %bidx, 128
  br label %loop
loop:
  %j = phi i32 [ 0, %entry ], [ %jn, %cont ]
  %acc = phi float [ 0.0, %entry ], [ %accn, %cont ]
  %idx = add i32 %base, %j
  %inb = icmp slt i32 %idx, %n
  br i1 %inb, label %body, label %cont
body:
  %pa = getelementptr float, ptr addrspace(1) %a, i32 %idx
  %x = load float, ptr addrspace(1) %pa
  %new = fadd float %acc, %x
  br label %cont
cont:
  %accn = phi float [ %acc, %loop ], [ %new, %body ]
  %jn = add i32 %j, 1
  %more = icmp slt i32 %jn, 128
  br i1 %more, label %loop, label %store
store:
  %po = getelementptr float, ptr addrspace(1) %partials, i32 %bidx
  store float %accn, ptr addrspace(1) %po
  ret void
}
".to_string()
}

fn partial_dot() -> String {
    "define ptx_kernel void @partial_dot_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %partials, i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %cta = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %blk = mul i32 %cta, 128
  %bidx = add i32 %blk, %tid
  %base = mul i32 %bidx, 128
  br label %loop
loop:
  %j = phi i32 [ 0, %entry ], [ %jn, %cont ]
  %acc = phi float [ 0.0, %entry ], [ %accn, %cont ]
  %idx = add i32 %base, %j
  %inb = icmp slt i32 %idx, %n
  br i1 %inb, label %body, label %cont
body:
  %pa = getelementptr float, ptr addrspace(1) %a, i32 %idx
  %pb = getelementptr float, ptr addrspace(1) %b, i32 %idx
  %x = load float, ptr addrspace(1) %pa
  %y = load float, ptr addrspace(1) %pb
  %prod = fmul float %x, %y
  %new = fadd float %acc, %prod
  br label %cont
cont:
  %accn = phi float [ %acc, %loop ], [ %new, %body ]
  %jn = add i32 %j, 1
  %more = icmp slt i32 %jn, 128
  br i1 %more, label %loop, label %store
store:
  %po = getelementptr float, ptr addrspace(1) %partials, i32 %bidx
  store float %accn, ptr addrspace(1) %po
  ret void
}
".to_string()
}

fn combine() -> String {
    "define ptx_kernel void @combine_f32(ptr addrspace(1) %partials, ptr addrspace(1) %out, i32 %num_partials, i32 %n, i32 %mean) {
entry:
  %gp = addrspacecast ptr addrspace(1) %partials to ptr
  %tot = call float @telvax_combine_array(ptr %gp, i32 %num_partials)
  %ismean = icmp ne i32 %mean, 0
  br i1 %ismean, label %div, label %store
div:
  %nf = sitofp i32 %n to float
  %res = fdiv float %tot, %nf
  br label %store
store:
  %val = phi float [ %tot, %entry ], [ %res, %div ]
  %po = getelementptr float, ptr addrspace(1) %out, i32 0
  store float %val, ptr addrspace(1) %po
  ret void
}
".to_string()
}

/// Device-resident AdamW update (`std.optim.step` with zero host transfers).
fn adamw() -> String {
    header(
        "adamw_f32",
        "ptr addrspace(1) %p, ptr addrspace(1) %g, ptr addrspace(1) %m, ptr addrspace(1) %v, ptr addrspace(1) %out_p, ptr addrspace(1) %out_m, ptr addrspace(1) %out_v, i32 %n, float %lr, float %b1, float %b2, float %eps, float %wd, float %c1, float %c2",
        "%n",
    ) + "body:
  %pp = getelementptr float, ptr addrspace(1) %p, i32 %i
  %pg = getelementptr float, ptr addrspace(1) %g, i32 %i
  %pm = getelementptr float, ptr addrspace(1) %m, i32 %i
  %pv = getelementptr float, ptr addrspace(1) %v, i32 %i
  %pop = getelementptr float, ptr addrspace(1) %out_p, i32 %i
  %pom = getelementptr float, ptr addrspace(1) %out_m, i32 %i
  %pov = getelementptr float, ptr addrspace(1) %out_v, i32 %i
  %pval = load float, ptr addrspace(1) %pp
  %gval = load float, ptr addrspace(1) %pg
  %mval = load float, ptr addrspace(1) %pm
  %vval = load float, ptr addrspace(1) %pv
  %om1 = fsub float 1.0, %b1
  %om2 = fsub float 1.0, %b2
  %m1 = fmul float %b1, %mval
  %m2 = fmul float %om1, %gval
  %mn = fadd float %m1, %m2
  %g2 = fmul float %gval, %gval
  %v1 = fmul float %b2, %vval
  %v2 = fmul float %om2, %g2
  %vn = fadd float %v1, %v2
  %mhat = fdiv float %mn, %c1
  %vhat = fdiv float %vn, %c2
  %sq = call float @llvm.sqrt.f32(float %vhat)
  %den = fadd float %sq, %eps
  %step = fdiv float %mhat, %den
  %decay = fmul float %wd, %pval
  %upd = fadd float %step, %decay
  %lrupd = fmul float %lr, %upd
  %pn = fsub float %pval, %lrupd
  store float %pn, ptr addrspace(1) %pop
  store float %mn, ptr addrspace(1) %pom
  store float %vn, ptr addrspace(1) %pov
  br label %done
" + FOOTER
}

/// Derivative of relu: 1.0 where x > 0, else 0.0.
fn gt_zero() -> String {
    unary(
        "gt_zero",
        "f32",
        "",
        "",
        "  %cmp = fcmp ogt float %x, 0.0\n  %r = select i1 %cmp, float 1.0, float 0.0\n",
    )
}

/// Broadcast a one-element device scalar to all `n` elements.
fn broadcast() -> String {
    "define ptx_kernel void @broadcast_f32(ptr addrspace(1) %a, ptr addrspace(1) %out, i32 %n) {\nentry:\n  %s = load float, ptr addrspace(1) %a\n  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n  %cta = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()\n  %dim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()\n  %i = add i32 %cta * %dim, %tid\n  %ok = icmp slt i32 %i, %n\n  br i1 %ok, label %body, label %done\nbody:\n  %po = getelementptr float, ptr addrspace(1) %out, i32 %i\n  store float %s, ptr addrspace(1) %po\n  br label %done\ndone:\n  ret void\n}\n".replace("%i = add i32 %cta * %dim, %tid", "%base = mul i32 %cta, %dim\n  %i = add i32 %base, %tid").to_string()
}

/// Transpose the last two dimensions of a row-major f32 matrix, on device.
fn transpose_2d() -> String {
    header(
        "transpose_2d_f32",
        "ptr addrspace(1) %a, ptr addrspace(1) %out, i32 %rows, i32 %cols",
        "%total",
    )
    .replace("  %ok = ", "  %total = mul i32 %rows, %cols\n  %ok = ")
        + "body:
  %r = sdiv i32 %i, %cols
  %c = srem i32 %i, %cols
  %src = mul i32 %c, %rows
  %si = add i32 %src, %r
  %pa = getelementptr float, ptr addrspace(1) %a, i32 %si
  %v = load float, ptr addrspace(1) %pa
  %po = getelementptr float, ptr addrspace(1) %out, i32 %i
  store float %v, ptr addrspace(1) %po
  br label %done
" + FOOTER
}

const ELEMENTWISE: &[&str] = &["add", "sub", "mul", "div", "scale", "relu", "sigmoid"];

/// The exact v1 kernel set: 13 f32 kernels, 8 f16 and 8 bf16 elementwise/matmul kernels.
pub fn all_kernels() -> Vec<&'static str> {
    let mut out = Vec::new();
    for &op in ELEMENTWISE {
        out.push(match op {
            "add" => "add_f32",
            "sub" => "sub_f32",
            "mul" => "mul_f32",
            "div" => "div_f32",
            "scale" => "scale_f32",
            "relu" => "relu_f32",
            _ => "sigmoid_f32",
        });
    }
    for &op in ELEMENTWISE {
        out.push(match op {
            "add" => "add_f16",
            "sub" => "sub_f16",
            "mul" => "mul_f16",
            "div" => "div_f16",
            "scale" => "scale_f16",
            "relu" => "relu_f16",
            _ => "sigmoid_f16",
        });
    }
    for &op in ELEMENTWISE {
        out.push(match op {
            "add" => "add_bf16",
            "sub" => "sub_bf16",
            "mul" => "mul_bf16",
            "div" => "div_bf16",
            "scale" => "scale_bf16",
            "relu" => "relu_bf16",
            _ => "sigmoid_bf16",
        });
    }
    out.extend([
        "matmul_f32",
        "matmul_f16",
        "matmul_bf16",
        "softmax_f32",
        "partial_sum_f32",
        "partial_dot_f32",
        "combine_f32",
        "adamw_f32",
        "gt_zero_f32",
        "broadcast_f32",
        "transpose_2d_f32",
    ]);
    out
}

fn kernel_def(name: &str) -> Option<String> {
    let (op, suffix) = name.rsplit_once('_')?;
    Some(match (op, suffix) {
        ("add", s) => binary("add", "fadd", s),
        ("sub", s) => binary("sub", "fsub", s),
        ("mul", s) => binary("mul", "fmul", s),
        ("div", s) => binary("div", "fdiv", s),
        ("scale", s) => unary("scale", s, "", ", float %s", "  %r = fmul float %x, %s\n"),
        ("relu", s) => unary(
            "relu",
            s,
            "",
            "",
            "  %r = call float @llvm.maxnum.f32(float %x, float 0.0)\n",
        ),
        ("sigmoid", s) => unary(
            "sigmoid",
            s,
            "",
            "",
            "  %neg = fneg float %x
  %nl = fmul float %neg, 0x3FF7154760000000
  %e = call float @llvm.nvvm.ex2.approx.f(float %nl)
  %den = fadd float %e, 1.0
  %r = fdiv float 1.0, %den
",
        ),
        ("matmul", s) => matmul(s),
        ("softmax", "f32") => softmax(),
        ("partial_sum", "f32") => partial_sum(),
        ("partial_dot", "f32") => partial_dot(),
        ("combine", "f32") => combine(),
        ("adamw", "f32") => adamw(),
        ("gt_zero", "f32") => gt_zero(),
        ("broadcast", "f32") => broadcast(),
        ("transpose_2d", "f32") => transpose_2d(),
        _ => return None,
    })
}

/// Kernel entry points that serve a `std.tensor` operation.
fn kernel_for(op: &str) -> Option<&'static str> {
    Some(match op {
        "add" => "add_f32",
        "sub" => "sub_f32",
        "mul" => "mul_f32",
        "div" => "div_f32",
        "scale" => "scale_f32",
        "relu" => "relu_f32",
        "sigmoid" => "sigmoid_f32",
        "matmul" => "matmul_f32",
        "softmax" => "softmax_f32",
        "sum" | "mean" => "partial_sum_f32",
        "dot" => "partial_dot_f32",
        _ => return None,
    })
}

/// The `std.tensor` operations in `program` that [`ptx`] has a kernel for.
pub fn used_ops(program: &telvax_hir::hir::Program) -> Vec<String> {
    crate::tensor_ops(program)
        .into_iter()
        .filter(|o| kernel_for(o).is_some())
        .collect()
}

/// Compiles the kernels for the operations `program` uses to PTX for compute capability `sm`
/// (for example `"sm_80"`).
pub fn ptx(program: &telvax_hir::hir::Program, sm: &str) -> Result<Ptx, String> {
    let all = crate::tensor_ops(program);
    let unsupported: Vec<String> = all
        .iter()
        .filter(|o| {
            kernel_for(o).is_none()
                && !matches!(
                    o.as_str(),
                    "zeros" | "from_vec" | "to_vec" | "reshape" | "transpose" | "argmax"
                )
        })
        .cloned()
        .collect();
    let mut names = Vec::new();
    for op in &all {
        if let Some(name) = kernel_for(op)
            && !names.contains(&name)
        {
            names.push(name);
        }
    }
    // Reductions and deterministic matmul always need the partial+combine kernels.
    if names.iter().any(|n| {
        matches!(
            *n,
            "partial_sum_f32" | "partial_dot_f32" | "matmul_f32" | "matmul_f16" | "matmul_bf16"
        )
    }) {
        for extra in ["partial_sum_f32", "partial_dot_f32", "combine_f32"] {
            if !names.contains(&extra) {
                names.push(extra);
            }
        }
    }
    // Every kernel used by the CUDA launcher is available in the emitted module.
    for extra in all_kernels() {
        if !names.contains(&extra) {
            names.push(extra);
        }
    }
    if names.is_empty() {
        return Err("the program uses no tensor operation that has a PTX kernel".into());
    }
    let mut ir = String::from(PRELUDE);
    for name in &names {
        ir.push_str(&kernel_def(name).expect("every listed kernel must have IR"));
    }
    let text = compile(&ir, sm)?;
    Ok(Ptx {
        text,
        kernels: names.into_iter().map(String::from).collect(),
        unsupported,
    })
}

/// Emits the complete v1 kernel module, used to produce `runtime/src/cuda/kernels.sm_80.ptx`.
pub fn all_ptx(sm: &str) -> Result<Ptx, String> {
    let names = all_kernels();
    let mut ir = String::from(PRELUDE);
    for name in &names {
        ir.push_str(&kernel_def(name).expect("every listed kernel must have IR"));
    }
    let text = compile(&ir, sm)?;
    Ok(Ptx {
        text,
        kernels: names.into_iter().map(String::from).collect(),
        unsupported: Vec::new(),
    })
}

fn compile(ir: &str, sm: &str) -> Result<String, String> {
    Target::initialize_nvptx(&InitializationConfig::default());
    let triple = TargetTriple::create("nvptx64-nvidia-cuda");
    let target = Target::from_triple(&triple).map_err(|e| e.to_string())?;
    let tm = target
        .create_target_machine(
            &triple,
            sm,
            "",
            OptimizationLevel::None,
            RelocMode::Default,
            CodeModel::Default,
        )
        .ok_or("cannot create an NVPTX target machine")?;
    let context = Context::create();
    let buffer = MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(), "telvax_ptx");
    let module = context
        .create_module_from_ir(buffer)
        .map_err(|e| format!("invalid kernel IR: {e}"))?;
    module.verify().map_err(|e| e.to_string())?;
    let out = tm
        .write_to_memory_buffer(&module, FileType::Assembly)
        .map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(out.as_slice())
        .trim_end_matches('\0')
        .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_verifies_and_lowers_to_ptx() {
        let program = {
            let src = r#"
fn f(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.softmax(std.tensor.sigmoid(std.tensor.relu(std.tensor.scale(std.tensor.matmul(std.tensor.sub(std.tensor.div(std.tensor.mul(std.tensor.add(a, b), b), b), a), b), 0.5))))

fn s(a: Tensor[f32, 16], b: Tensor[f32, 16]) -> f32:
    std.tensor.sum(a) + std.tensor.mean(a) + std.tensor.dot(a, b)
"#;
            let (ast, errs) = telvax_parser::parse(src);
            assert!(errs.is_empty(), "{errs:?}");
            let (hir, d) = telvax_hir::lower(&ast.unwrap());
            assert!(
                d.is_empty(),
                "{:?}",
                d.iter().map(|d| &d.message).collect::<Vec<_>>()
            );
            hir
        };
        let out = ptx(&program, "sm_80").unwrap();
        assert!(out.text.contains(".target sm_80"), "{}", out.text);
        assert!(out.text.contains(".address_size 64"));
        for k in &out.kernels {
            assert!(
                out.text.contains(&format!(".visible .entry {k}(")),
                "no entry `{k}` in\n{}",
                out.text
            );
        }
        assert_eq!(out.kernels.len(), all_kernels().len(), "{:?}", out.kernels);
        assert!(out.text.contains("ex2.approx"));
        assert!(
            !out.text.contains("atom.global.add.f32"),
            "atomic reduction is not deterministic"
        );
        assert!(
            !out.text.contains("fma.rn.f32"),
            "FMA contraction violates accum.rs"
        );
        assert!(out.text.contains("partial_sum_f32"));
        assert!(out.text.contains("partial_dot_f32"));
        assert!(out.text.contains("combine_f32"));
        assert!(out.text.contains("cvt.rn.bf16.f32"));
        assert!(out.text.contains("cvt.rn.f16.f32"));
    }

    #[test]
    fn embedded_runtime_ptx_matches_emitted_kernels() {
        let out = all_ptx("sm_80").unwrap();
        let embedded = include_str!("../../../runtime/src/cuda/kernels.sm_80.ptx");
        assert_eq!(
            out.text, embedded,
            "regenerate kernels.sm_80.ptx with the test helper"
        );
    }

    #[test]
    #[ignore = "run with TELVAX_REGEN_PTX=1 to regenerate runtime/src/cuda/kernels.sm_80.ptx"]
    fn regenerate_embedded_ptx() {
        if std::env::var("TELVAX_REGEN_PTX").as_deref() != Ok("1") {
            return;
        }
        let out = all_ptx("sm_80").unwrap();
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../runtime/src/cuda/kernels.sm_80.ptx"
        );
        std::fs::write(path, &out.text).unwrap();
    }
}
