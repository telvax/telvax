use std::process::Command;

const TELVAX: &str = env!("CARGO_BIN_EXE_telvax");

const SRC: &str = r#"
fn layer(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 4]) -> Tensor[f32, 2, 4]:
    std.tensor.softmax(std.tensor.relu(std.tensor.matmul(x, w)))
"#;

fn emit(kind: &str) -> (bool, String, String) {
    let dir = std::env::temp_dir().join(format!("telvax-accel-{}-{kind}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("layer.tvx");
    std::fs::write(&file, SRC).unwrap();
    let out = Command::new(TELVAX)
        .args(["build", file.to_str().unwrap(), "--emit", kind])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn emits_stablehlo() {
    let (ok, out, err) = emit("stablehlo");
    assert!(ok, "{err}");
    assert!(out.contains("func.func @layer") && out.contains("stablehlo.dot_general"));
}

#[test]
fn emits_device_kernel_manifest() {
    let src = r#"
fn net(a: Tensor[f32, 4, 4], b: Tensor[f32, 4, 4]) -> Tensor[f32, 4, 4]:
    std.tensor.add(std.tensor.to_device(a), std.tensor.to_device(b))

fn bad(a: Tensor[f32, 4]) -> Tensor[f32, 4]:
    std.tensor.ln(std.tensor.to_device(a))
"#;
    let dir = std::env::temp_dir().join(format!("telvax-device-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("device.tvx");
    std::fs::write(&file, src).unwrap();
    let out = Command::new(TELVAX)
        .args(["build", file.to_str().unwrap(), "--emit", "device"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(out.status.success(), "{stderr}");
    assert!(stdout.contains("add_f32"), "{stdout}");
    assert!(stdout.contains("transfers: to_device"), "{stdout}");
    assert!(
        stderr.contains("`std::tensor::ln` has no device kernel"),
        "{stderr}"
    );
}

#[cfg(feature = "llvm")]
#[test]
fn emits_ptx() {
    let (ok, out, err) = emit("ptx");
    assert!(ok, "{err}");
    assert!(out.contains(".visible .entry matmul_f32(") && out.contains(".target sm_80"));
}

#[cfg(not(feature = "llvm"))]
#[test]
fn ptx_needs_llvm() {
    let (ok, _, err) = emit("ptx");
    assert!(!ok && err.contains("needs LLVM"), "{err}");
}

#[cfg(feature = "llvm")]
#[test]
fn build_reports_the_unsupported_construct() {
    let dir =
        std::env::temp_dir().join(format!("telvax-report-{}-{}", std::process::id(), line!()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("unsupported.tvx");
    let src = r#"
fn f(x: Result[i32, Text]) -> i32:
    1

fn main() -> i32:
    f(Ok(1))
"#;
    std::fs::write(&file, src).unwrap();
    let out = Command::new(TELVAX)
        .args(["build", file.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("native build refused"), "{err}");
    assert!(err.contains("in `f`") && err.contains("Result"), "{err}");
    assert!(err.contains("unsupported.tvx:2"), "{err}");
}
