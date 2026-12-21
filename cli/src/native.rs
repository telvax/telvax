//! Native backend commands (`jit`, `build`), available with the `llvm` feature.

#[cfg(feature = "llvm")]
mod imp {
    use crate::{CliError, check, failed};
    use std::path::Path;
    use telvax_codegen::{
        OptLevel, build_executable_with, build_object_with, llvm_ir_with, optimize_ir,
    };
    use telvax_mlir::JitValue;

    /// Print a compact list of the source constructs the native backend refused. Each lowering
    /// error carries a `construct: ...` note and the function it came from, so users can see
    /// exactly what to rewrite (or leave on the interpreter path) without reading full IR dumps.
    fn report(err: telvax_codegen::BuildError, file: &str) -> CliError {
        if let telvax_codegen::BuildError::Diagnostics(diags) = &err {
            let src = std::fs::read_to_string(file).unwrap_or_default();
            eprint!("{}", telvax_diagnostics::render(file, &src, diags, false));
            let mut rejected: Vec<(usize, String, String)> = Vec::new();
            for d in diags {
                let Some(construct) = d
                    .notes
                    .iter()
                    .find_map(|n| n.strip_prefix("construct: "))
                else {
                    continue;
                };
                let function = d
                    .notes
                    .iter()
                    .find_map(|n| n.strip_prefix("in function `"))
                    .map(|n| n.trim_end_matches('`').to_string())
                    .unwrap_or_else(|| "<module>".into());
                let line = src[..d.span.start.min(src.len())]
                    .bytes()
                    .filter(|&b| b == b'\n')
                    .count()
                    + 1;
                rejected.push((line, function, construct.to_string()));
            }
            if !rejected.is_empty() {
                eprintln!("\nnative build refused {} construct(s):", rejected.len());
                for (line, function, construct) in rejected {
                    eprintln!("  {file}:{line} in `{function}`: {construct}");
                }
                eprintln!("rewrite these constructs or run the program with `telvax run`.");
            }
            if diags.iter().any(|d| d.message.contains("native table")) {
                eprintln!(
                    "note: this program stays on the interpreter path; run it with `telvax run`"
                );
            }
        }
        CliError::Failed(err.to_string())
    }

    fn jit_arg(raw: &str) -> JitValue {
        if let Ok(i) = raw.parse::<i64>() {
            JitValue::Int(i)
        } else if let Ok(x) = raw.parse::<f64>() {
            JitValue::Float(x)
        } else {
            JitValue::Bool(raw == "true")
        }
    }

    pub fn jit(file: &str, func: &str, args: &[&str]) -> Result<(), CliError> {
        let (caps, args) = crate::take_allow(args)?;
        unsafe {
            std::env::set_var("TELVAX_NATIVE_CAPS", caps.to_allow_list());
        }
        let (quant, args) = crate::take_quantize(&args)?;
        let hir = check(file)?;
        let args: Vec<_> = args.iter().map(|a| jit_arg(a)).collect();
        match telvax_mlir::jit_call_with(&hir, func, &args, quant) {
            Ok(JitValue::Int(i)) => println!("{i}"),
            Ok(JitValue::Float(x)) => println!("{x}"),
            Ok(JitValue::Bool(b)) => println!("{}", if b { "True" } else { "False" }),
            Ok(JitValue::Unit) => println!("None"),
            Err(e) => return failed(e),
        }
        Ok(())
    }

    pub fn build(file: &str, flags: &[&str]) -> Result<(), CliError> {
        let (caps, flags) = crate::take_allow(flags)?;
        unsafe {
            std::env::set_var("TELVAX_NATIVE_CAPS", caps.to_allow_list());
        }
        let (quant, flags) = crate::take_quantize(&flags)?;
        let (mut out, mut emit, mut opt) = (None, "exe", 2u8);
        let mut it = flags.iter();
        while let Some(flag) = it.next() {
            match (*flag, it.next()) {
                ("-o", Some(p)) => out = Some(*p),
                ("--emit", Some(k)) => emit = k,
                ("-O", Some(n)) => {
                    opt = n
                        .parse()
                        .or_else(|_| failed(format!("invalid optimisation level `{n}`")))?
                }
                _ => return Err(CliError::Usage),
            }
        }
        let hir = check(file)?;
        let stem = Path::new(file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        let opt = OptLevel(opt);
        let wrote = |p: &str| eprintln!("wrote {p}");
        match emit {
            "mlir" => {
                let text = telvax_mlir::emit_mlir_with(&hir, false, quant)
                    .map_err(|d| report(telvax_codegen::BuildError::Diagnostics(d), file))?;
                print!("{text}");
            }
            "llvm-ir" => {
                let ir = llvm_ir_with(&hir, quant).map_err(|e| report(e, file))?;
                print!("{}", optimize_ir(&ir, opt).map_err(|e| report(e, file))?);
            }
            "obj" => {
                let path = out.map_or_else(|| format!("{stem}.o"), str::to_string);
                build_object_with(&hir, opt, quant, Path::new(&path))
                    .map_err(|e| report(e, file))?;
                wrote(&path);
            }
            "exe" => {
                let path = out.map_or_else(|| stem.to_string(), str::to_string);
                build_executable_with(&hir, opt, quant, Path::new(&path))
                    .map_err(|e| report(e, file))?;
                wrote(&path);
            }
            other => return failed(format!("unknown --emit kind `{other}`")),
        }
        Ok(())
    }
}

#[cfg(not(feature = "llvm"))]
mod imp {
    use crate::{CliError, failed};

    const MSG: &str = "this `telvax` was built without the native backend; rebuild with `--features llvm` (see scripts/llvm-env.sh)";

    pub fn jit(_: &str, _: &str, _: &[&str]) -> Result<(), CliError> {
        failed(MSG)
    }

    pub fn build(_: &str, _: &[&str]) -> Result<(), CliError> {
        failed(MSG)
    }
}

pub use imp::jit;

use crate::{CliError, failed};

/// `telvax build`; `--emit stablehlo|ptx` are handled here, the rest by the native backend.
pub fn build(file: &str, flags: &[&str]) -> Result<(), CliError> {
    let kind = flags
        .iter()
        .position(|f| *f == "--emit")
        .and_then(|i| flags.get(i + 1).copied());
    match kind {
        Some("stablehlo") => stablehlo(file),
        Some("device") => device(file),
        Some("ptx") => ptx(file, flags),
        _ => imp::build(file, flags),
    }
}

/// Prints the device-kernel manifest: the kernels a program needs over device-resident tensors,
/// its explicit transfers, and any `std.tensor` construct that cannot run on the device path.
fn device(file: &str) -> Result<(), crate::CliError> {
    let checked = crate::check_project(file)?;
    let out = telvax_accel::device_kernels(&checked.hir);
    println!("kernels: {}", out.kernels.join(", "));
    println!("transfers: {}", out.transfers.join(", "));
    for u in &out.unsupported {
        eprintln!(
            "device: function `{}` is unsupported: `std::tensor::{}` has no device kernel (byte {}..{})",
            u.function, u.op, u.span.start, u.span.end
        );
    }
    if out.kernels.is_empty() && out.transfers.is_empty() {
        return failed("no device tensor operation in this program");
    }
    Ok(())
}

fn stablehlo(file: &str) -> Result<(), crate::CliError> {
    let checked = crate::check_project(file)?;
    let out = telvax_accel::stablehlo(&checked.hir).map_err(|d| {
        CliError::Failed(
            d.iter()
                .map(|d| d.message.clone())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    print!("{}", out.text);
    for (name, why) in &out.skipped {
        eprintln!("skipped `{name}`: {why}");
    }
    if out.emitted.is_empty() {
        return failed("no function could be translated to StableHLO");
    }
    Ok(())
}

#[cfg(feature = "llvm")]
fn ptx(file: &str, flags: &[&str]) -> Result<(), CliError> {
    let sm = flags
        .iter()
        .position(|f| *f == "--sm")
        .and_then(|i| flags.get(i + 1).copied())
        .unwrap_or("sm_80");
    let checked = crate::check_project(file)?;
    let out = telvax_accel::ptx(&checked.hir, sm).or_else(failed)?;
    print!("{}", out.text);
    for op in &out.unsupported {
        eprintln!("no PTX kernel for `std::tensor::{op}`");
    }
    Ok(())
}

#[cfg(not(feature = "llvm"))]
fn ptx(_: &str, _: &[&str]) -> Result<(), CliError> {
    failed("PTX generation needs LLVM; rebuild with `--features llvm` (see scripts/llvm-env.sh)")
}
