//! RFC 0036: in the normal build `std.onnx` / `std.tokenize` are capabilities. `std.onnx.load` reports a missing
//! or incompatible ONNX Runtime library with the `tvpm install onnx-runtime` hint; `std.tokenize` is available
//! because tokenizers is pure Rust.

#![cfg(feature = "onnx-dynamic")]

use telvax_runtime::{Interp, Value};

const PROGRAM: &str = r#"
from std.onnx import OnnxModel
from std.tokenize import Tokenizer

fn load_model(p: Text) -> Result[OnnxModel, Text]:
    return std.onnx.load(p)

fn load_tokenizer(p: Text) -> Result[Tokenizer, Text]:
    return std.tokenize.load(p)
"#;

fn interp() -> Interp {
    let (ast, perrs) = telvax_parser::parse(PROGRAM);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::with_caps(hir, false, telvax_runtime::Caps::ALL).expect("globals should initialise")
}

fn err(v: Value) -> String {
    match v {
        Value::Err(e) => match *e {
            Value::Str(s) => s.to_string(),
            other => panic!("expected a Text error, found {other:?}"),
        },
        other => panic!("expected Err, found {other:?}"),
    }
}

/// A failed load is not cached, and ort's global library is only set by a successful `init_from`. That lets one
/// test check the missing-library path first and then the real-library path in the same process.
#[test]
fn capability_lookup_reports_missing_and_then_loads_a_real_library() {
    let old_cap = std::env::var_os("TELVAX_CAP_PATH");
    let old_home = std::env::var_os("HOME");
    let i = interp();

    // 1. No installed library: the error names the install command and lists what was searched.
    unsafe {
        std::env::set_var(
            "TELVAX_CAP_PATH",
            "/telvax/no-such-capability/libonnxruntime.so",
        );
        std::env::set_var("HOME", "/telvax/no-such-home");
    }
    let missing = i
        .call("load_model", vec![Value::str("/no-such-model.onnx")])
        .expect_err("a missing capability is a runtime error");
    let text = missing.to_string();
    assert!(
        text.contains("std.onnx: ONNX Runtime is not installed; run `tvpm install onnx-runtime`"),
        "{text}"
    );
    assert!(
        text.contains("no-such-capability") && text.contains("libonnxruntime"),
        "{text}"
    );
    assert!(text.contains(".telvax") && text.contains("caps"), "{text}");

    // 1b. A capability directory holding a versioned library (as `tvpm` installs it): the scan finds
    //     the file, and a non-library still gives the same named error, never a panic.
    let dir = std::env::temp_dir().join(format!("telvax-cap-dir-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create the fake capability directory");
    let fake = dir.join("libonnxruntime.so.1.32.0");
    std::fs::write(&fake, b"not an ONNX Runtime shared library").expect("write the fake library");
    unsafe { std::env::set_var("TELVAX_CAP_PATH", &dir) };
    let bad = i
        .call("load_model", vec![Value::str("/no-such-model.onnx")])
        .expect_err("an incompatible library is a runtime error");
    let text = bad.to_string();
    assert!(text.contains("tvpm install onnx-runtime"), "{text}");
    assert!(text.contains(&fake.display().to_string()), "{text}");
    let _ = std::fs::remove_file(&fake);

    // 2. A real library: the capability is found, so the error is about the (absent) model, not the install hint.
    //    Point `TELVAX_TEST_ONNX_LIB` at a prebuilt libonnxruntime.so to exercise this half.
    if let Some(lib) = std::env::var_os("TELVAX_TEST_ONNX_LIB") {
        let lib = std::path::PathBuf::from(lib);
        assert!(
            lib.is_file(),
            "TELVAX_TEST_ONNX_LIB={} is not a file",
            lib.display()
        );
        unsafe { std::env::set_var("TELVAX_CAP_PATH", &lib) };
        let got = i
            .call("load_model", vec![Value::str("/no-such-model.onnx")])
            .expect("with a library the call reaches the model loader");
        let text = err(got);
        assert!(text.contains("cannot load the model"), "{text}");
        assert!(!text.contains("tvpm install onnx-runtime"), "{text}");
    }

    match old_cap {
        Some(v) => unsafe { std::env::set_var("TELVAX_CAP_PATH", v) },
        None => unsafe { std::env::remove_var("TELVAX_CAP_PATH") },
    }
    match old_home {
        Some(v) => unsafe { std::env::set_var("HOME", v) },
        None => unsafe { std::env::remove_var("HOME") },
    }
}

#[test]
fn tokenize_is_available_in_the_normal_build() {
    let i = interp();
    let got = i
        .call(
            "load_tokenizer",
            vec![Value::str("/no-such-tokenizer.json")],
        )
        .expect("std.tokenize is in the core, not a build-time feature");
    let text = err(got);
    assert!(text.contains("cannot read the tokenizer"), "{text}");
    assert!(!text.contains("telvax-onnx"), "{text}");
}
