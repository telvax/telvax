#![cfg(feature = "llvm")]

//! Differential tests for the phase-1 native table lowering: the JIT and the interpreter run the
//! same program on the same CSV and must agree on values, on the `describe()` JSON and on errors.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use telvax_mlir::{JitValue, jit_call};
use telvax_runtime::{Interp, Value};

static N: AtomicUsize = AtomicUsize::new(0);

fn fixture() -> (PathBuf, PathBuf) {
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tv-native-tables-{}-{}", std::process::id(), n));
    fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("data.csv");
    let out = dir.join("profile.json");
    fs::write(
        &csv,
        "id,region,units,price,when\n\
         1,north,10,2.5,2026-01-01\n\
         2,south,4,10.0,2026-01-02\n\
         3,north,7,3.0,\n\
         4,east,12,1.5,2026-01-04\n\
         5,south,9,4.0,2026-01-05\n",
    )
    .unwrap();
    (csv, out)
}

fn hir(src: &str) -> telvax_hir::hir::Program {
    let (ast, errs) = telvax_parser::parse(src);
    assert!(errs.is_empty(), "{errs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    hir
}

fn source(csv: &Path, out: &Path) -> String {
    format!(
        r#"
type Row:
    id: Int
    region: Text
    units: Int
    price: Float
    when: Date?

fn rows() -> u64:
    let t: Table[Row] = read_csv("{csv}")
    t.len()

fn head_count() -> u64:
    let t: Table[Row] = read_csv("{csv}")
    t.head(2).len()

fn tail_count() -> u64:
    let t: Table[Row] = read_csv("{csv}")
    t.tail(3).len()

fn sorted_first() -> u64:
    let t: Table[Row] = read_csv("{csv}")
    t.sort_by_desc("units").head(1).len()

fn dropped() -> u64:
    let t: Table[Row] = read_csv("{csv}")
    t.sort_by("id").head(3).len()

fn grouped() -> u64:
    let t: Table[Row] = read_csv("{csv}")
    t.group_by(["region"], ["units:sum", "price:mean"]).len()

fn profile():
    let t: Table[Row] = read_csv("{csv}")
    t.describe().to_json("{out}")

fn total_units() -> Int:
    let t: Table[Row] = read_csv("{csv}")
    std.table.sum(t, "units")

fn total_price() -> Float:
    let t: Table[Row] = read_csv("{csv}")
    std.table.sum(t, "price")

fn mean_price() -> Float:
    let t: Table[Row] = read_csv("{csv}")
    std.table.mean(t, "price")
"#,
        csv = csv.display(),
        out = out.display(),
    )
}

fn both(_csv: &PathBuf, _out: &PathBuf, program: &telvax_hir::hir::Program, f: &str) -> (i64, i64) {
    let native = match jit_call(program, f, &[]) {
        Ok(JitValue::Int(i)) => i,
        Ok(other) => panic!("{f}: unexpected JIT value {other:?}"),
        Err(e) => panic!("{f}: JIT failed: {e}"),
    };
    let interp = Interp::new(program.clone()).unwrap();
    let Value::Int(want) = interp.call(f, vec![]).unwrap() else {
        panic!("{f}: interpreter did not return an Int");
    };
    (native, want)
}

fn both_float(
    _csv: &PathBuf,
    _out: &PathBuf,
    program: &telvax_hir::hir::Program,
    f: &str,
) -> (f64, f64) {
    let native = match jit_call(program, f, &[]) {
        Ok(JitValue::Float(x)) => x,
        Ok(other) => panic!("{f}: unexpected JIT value {other:?}"),
        Err(e) => panic!("{f}: JIT failed: {e}"),
    };
    let interp = Interp::new(program.clone()).unwrap();
    let Value::Float(want) = interp.call(f, vec![]).unwrap() else {
        panic!("{f}: interpreter did not return a Float");
    };
    (native, want)
}

#[test]
fn scalar_reductions_match_the_interpreter_on_the_jit() {
    let (csv, out) = fixture();
    let program = hir(&source(&csv, &out));
    for f in ["total_price", "mean_price"] {
        let (native, want) = both_float(&csv, &out, &program, f);
        assert!(
            (native - want).abs() < 1e-12,
            "{f}: native {native} != interpreter {want}"
        );
    }
    let (native, want) = both(&csv, &out, &program, "total_units");
    assert_eq!(native, want, "total_units: native and interpreter disagree");
}

/// Call the reduction ABI directly: generated code reaches the same dispatcher with the same
/// result tags, but a null scalar cannot be returned from a lowered function yet (RFC 0044).
fn scalar_call(csv: &Path, op: &str, result: &str) -> *mut std::ffi::c_void {
    let json_path = serde_json::to_string(&csv.display().to_string()).unwrap();
    let read_args = format!("[{json_path}]");
    let schemas = serde_json::json!([{
        "name": "Row",
        "fields": [["id", "i64"], ["units", "i64?"]]
    }])
    .to_string();
    let call = |h, a: &str, r: &str| unsafe {
        telvax_runtime::native_table::tv_nt_call(
            h,
            std::ptr::null(),
            if h.is_null() { "read_csv" } else { op }.as_ptr(),
            if h.is_null() { 8 } else { op.len() },
            a.as_ptr(),
            a.len(),
            schemas.as_ptr(),
            schemas.len(),
            r.as_ptr(),
            r.len(),
        )
    };
    let table = call(std::ptr::null(), &read_args, "0");
    assert!(!table.is_null(), "read_csv failed");
    let arg = r#"["units"]"#;
    let h = call(table, arg, result);
    unsafe { telvax_runtime::native_table::tv_nt_drop(table) };
    if h.is_null() {
        let mut buf = vec![0u8; 512];
        let n = unsafe { telvax_runtime::native_table::tv_nt_error(buf.as_mut_ptr(), buf.len()) };
        panic!("{op}: {}", String::from_utf8_lossy(&buf[..n]));
    }
    h
}

#[test]
fn nullable_scalar_crosses_the_abi_with_a_null_flag() {
    let (dir, _) = fixture();
    let csv = dir.parent().unwrap().join(format!(
        "{}-nulls.csv",
        dir.file_name().unwrap().to_string_lossy()
    ));
    std::fs::write(&csv, "id,units\n1,\n2,\n").unwrap();

    unsafe {
        let h = scalar_call(&csv, "sum", "#int?");
        assert!(!h.is_null());
        assert_eq!(telvax_runtime::native_table::tv_nt_is_null(h), 1);
        telvax_runtime::native_table::tv_nt_drop(h);

        let csv_ok = dir.parent().unwrap().join(format!(
            "{}-values.csv",
            dir.file_name().unwrap().to_string_lossy()
        ));
        std::fs::write(&csv_ok, "id,units\n1,4\n2,6\n").unwrap();
        let h = scalar_call(&csv_ok, "sum", "#int?");
        assert!(!h.is_null());
        assert_eq!(telvax_runtime::native_table::tv_nt_is_null(h), 0);
        assert_eq!(telvax_runtime::native_table::tv_nt_i64(h), 10);
        telvax_runtime::native_table::tv_nt_drop(h);

        let h = scalar_call(&csv_ok, "mean", "#float?");
        assert!(!h.is_null());
        assert_eq!(telvax_runtime::native_table::tv_nt_is_null(h), 0);
        assert_eq!(telvax_runtime::native_table::tv_nt_f64(h), 5.0);
        telvax_runtime::native_table::tv_nt_drop(h);
    }
}

#[test]
fn read_csv_and_phase1_ops_match_the_interpreter() {
    let (csv, out) = fixture();
    let program = hir(&source(&csv, &out));
    for f in [
        "rows",
        "head_count",
        "tail_count",
        "sorted_first",
        "dropped",
        "grouped",
    ] {
        let (native, want) = both(&csv, &out, &program, f);
        assert_eq!(native, want, "{f}: native and interpreter disagree");
    }
}

#[test]
fn describe_to_json_matches_the_interpreter_byte_for_byte() {
    let (csv, out) = fixture();
    let program = hir(&source(&csv, &out));

    jit_call(&program, "profile", &[]).unwrap();
    let native = fs::read_to_string(&out).unwrap();

    fs::remove_file(&out).unwrap();
    let interp = Interp::new(program.clone()).unwrap();
    interp.call("profile", vec![]).unwrap();
    let want = fs::read_to_string(&out).unwrap();

    assert_eq!(native, want, "the native describe profile differs");
    assert!(
        want.contains("north"),
        "the profile must list distinct values"
    );
    assert!(
        want.contains("\"nulls\": 1"),
        "the empty Date cell must be counted as null"
    );
}

#[test]
fn runtime_errors_match_the_interpreter() {
    let (csv, out) = fixture();
    let src = format!(
        r#"
type Row:
    id: Int
    region: Text

fn bad():
    let t: Table[Row] = read_csv("{csv}")
    t.sort_by("nosuch")
"#,
        csv = csv.display()
    );
    let program = hir(&src);
    let interp = Interp::new(program.clone()).unwrap();
    let err = interp.call("bad", vec![]).unwrap_err().to_string();

    // Call the ABI directly: generated code prints this same message before aborting.
    let json_path = serde_json::to_string(&csv.display().to_string()).unwrap();
    let args = format!("[{json_path}]");
    let schemas = serde_json::json!([{
        "name": "Row",
        "fields": [["id", "i64"], ["region", "String"]]
    }])
    .to_string();
    let result = "0";
    let null = std::ptr::null();
    unsafe {
        let t = telvax_runtime::native_table::tv_nt_call(
            null,
            null,
            "read_csv".as_ptr(),
            8,
            args.as_ptr(),
            args.len(),
            schemas.as_ptr(),
            schemas.len(),
            "0".as_ptr(),
            1,
        );
        assert!(!t.is_null());
        let bad = telvax_runtime::native_table::tv_nt_call(
            t,
            null,
            "sort_by".as_ptr(),
            7,
            b"[\"nosuch\"]".as_ptr(),
            10,
            schemas.as_ptr(),
            schemas.len(),
            result.as_ptr(),
            1,
        );
        assert!(bad.is_null());
        let mut buf = vec![0u8; 512];
        let n = telvax_runtime::native_table::tv_nt_error(buf.as_mut_ptr(), buf.len());
        let native = String::from_utf8_lossy(&buf[..n]).into_owned();
        assert_eq!(native, err, "native and interpreter error messages differ");
        telvax_runtime::native_table::tv_nt_drop(t);
    }
    let _ = out;
}

#[test]
fn unsupported_table_operations_are_diagnosed_with_a_span() {
    let src = r#"
type Row:
    id: Int

fn f(t: Table[Row]) -> Table[Row]:
    t.sql("SELECT * FROM t")
"#;
    let program = hir(src);
    let diags = telvax_mlir::emit_mlir(&program, false).unwrap_err();
    let first = diags
        .iter()
        .find(|d| d.message.contains("table operation"))
        .expect("a diagnostic naming the unsupported construct");
    assert!(first.message.contains("sql"), "{first:?}");
    assert!(
        first.span.start > 0 && first.span.end > first.span.start,
        "{first:?}"
    );
}

/// Timing harness for the differential table benchmark. Ignored by default: run with
/// `TV_TABLE_CSV=<csv> cargo test -p telvax_mlir --features llvm --test native_tables bench_report -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_report() {
    let path = std::env::var("TV_TABLE_CSV").expect("set TV_TABLE_CSV to a generated CSV");
    let out = std::env::temp_dir().join("tv-native-bench-profile.json");
    let src = format!(
        r#"
type Row:
    id: Int
    region: Text
    units: Int
    price: Float

fn describe():
    let t: Table[Row] = read_csv("{path}")
    t.describe().to_json("{out}")

fn grouped() -> u64:
    let t: Table[Row] = read_csv("{path}")
    t.group_by(["region"], ["units:sum", "price:mean"]).len()
"#,
        path = path,
        out = out.display(),
    );
    let program = hir(&src);
    for (label, native) in [
        ("describe", true),
        ("describe", false),
        ("grouped", true),
        ("grouped", false),
    ] {
        let mut times = Vec::new();
        for round in 0..6 {
            let start = std::time::Instant::now();
            if native {
                jit_call(&program, label, &[]).unwrap();
            } else {
                Interp::new(program.clone())
                    .unwrap()
                    .call(label, vec![])
                    .unwrap();
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if round > 0 {
                times.push(ms);
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH {label} {}: {:.1} ms",
            if native { "native" } else { "interpreter" },
            times[2]
        );
    }
}

#[test]
fn group_by_all_reducers_match_the_interpreter() {
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tv-native-groupby-{}-{}", std::process::id(), n));
    fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("nulls.csv");
    fs::write(
        &csv,
        "k,v,f\n\
         a,2,1.5\n\
         a,4,2.0\n\
         a,1,2.5\n\
         b,8,3.0\n\
         b,1,4.0\n",
    )
    .unwrap();
    let src = format!(
        r#"
type R:
    k: Text
    v: Int
    f: Float

fn grouped_all() -> u64:
    let t: Table[R] = read_csv("{csv}")
    t.group_by(["k"], ["v:count", "v:sum", "v:min", "v:max", "f:mean"]).len()
"#,
        csv = csv.display()
    );
    let program = hir(&src);
    let (native, want) = both(&csv, &csv, &program, "grouped_all");
    assert_eq!(native, want, "native group_by with all reducers differs");
    assert_eq!(want, 2, "two distinct keys");
}

#[test]
fn filter_and_with_column_match_the_interpreter() {
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tv-native-closure-{}-{}", std::process::id(), n));
    fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("data.csv");
    fs::write(
        &csv,
        "id,score,region\n1,0.9,north\n2,0.2,south\n3,1.5,north\n4,0.7,east\n",
    )
    .unwrap();
    let src = format!(
        r#"
type Row:
    id: Int
    score: Float
    region: Text

fn filter_profile():
    let t: Table[Row] = read_csv("{csv}")
    t.filter(r => r.score > 0.5).describe().to_json("{csv}.filter.json")

fn add_profile():
    let t: Table[Row] = read_csv("{csv}")
    t.with_column("double", r => r.id * 2).describe().to_json("{csv}.add.json")

fn optional_profile():
    let t: Table[Row] = read_csv("{csv}")
    t.with_column("label", r => Some(r.region)).describe().to_json("{csv}.opt.json")
"#,
        csv = csv.display()
    );
    let program = hir(&src);
    for (name, suffix) in [
        ("filter_profile", "filter"),
        ("add_profile", "add"),
        ("optional_profile", "opt"),
    ] {
        let out = format!("{}.{}.json", csv.display(), suffix);
        jit_call(&program, name, &[]).unwrap();
        let native = fs::read_to_string(&out).unwrap();
        fs::remove_file(&out).unwrap();
        Interp::new(program.clone())
            .unwrap()
            .call(name, vec![])
            .unwrap();
        let want = fs::read_to_string(&out).unwrap();
        assert_eq!(native, want, "{name}: native closure result differs");
    }
}

#[test]
fn closure_errors_match_the_interpreter() {
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tv-native-closure-err-{}-{}",
        std::process::id(),
        n
    ));
    fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("data.csv");
    fs::write(&csv, "id,score\n1,0.9\n2,0.2\n").unwrap();
    let src = format!(
        r#"
type Row:
    id: Int
    score: Float

fn bad():
    let t: Table[Row] = read_csv("{csv}")
    t.with_column("bad", r => r.id / 0)
"#,
        csv = csv.display()
    );
    let program = hir(&src);
    let err = Interp::new(program.clone())
        .unwrap()
        .call("bad", vec![])
        .unwrap_err()
        .to_string();

    let json_path = serde_json::to_string(&csv.display().to_string()).unwrap();
    let read_args = format!("[{json_path}]");
    let schemas = serde_json::json!([
        {"name": "Row", "fields": [["id", "i64"], ["score", "f64"]]},
        {"name": "WithBad", "fields": [["id", "i64"], ["score", "f64"], ["bad", "i64"]]}
    ])
    .to_string();
    let closure = r#"@tv_closure:{"k":"o","op":"Div","l":{"k":"c","n":"id"},"r":{"k":"i","v":0}}"#;
    let args = format!("[\"bad\",\"{}\"]", closure.replace('"', "\\\""));
    unsafe {
        let t = telvax_runtime::native_table::tv_nt_call(
            std::ptr::null(),
            std::ptr::null(),
            "read_csv".as_ptr(),
            8,
            read_args.as_ptr(),
            read_args.len(),
            schemas.as_ptr(),
            schemas.len(),
            "0".as_ptr(),
            1,
        );
        assert!(!t.is_null());
        let bad = telvax_runtime::native_table::tv_nt_call(
            t,
            std::ptr::null(),
            "with_column".as_ptr(),
            11,
            args.as_ptr(),
            args.len(),
            schemas.as_ptr(),
            schemas.len(),
            "1".as_ptr(),
            1,
        );
        assert!(bad.is_null());
        let mut buf = vec![0u8; 512];
        let len = telvax_runtime::native_table::tv_nt_error(buf.as_mut_ptr(), buf.len());
        let native = String::from_utf8_lossy(&buf[..len]).into_owned();
        assert_eq!(
            native, err,
            "native closure error differs from the interpreter"
        );
        telvax_runtime::native_table::tv_nt_drop(t);
    }
}

#[test]
fn unsupported_closure_body_is_diagnosed_with_a_span() {
    let src = r#"
type Row:
    id: Int

fn keep(x: Int) -> Int:
    x

fn f(t: Table[Row]) -> Table[Row]:
    t.filter(r => keep(r.id) > 0)
"#;
    let program = hir(src);
    let diags = telvax_mlir::emit_mlir(&program, false).unwrap_err();
    let first = diags
        .iter()
        .find(|d| d.message.contains("closure body"))
        .expect("a diagnostic naming the unsupported closure body");
    assert!(
        first.span.start > 0 && first.span.end > first.span.start,
        "{first:?}"
    );
}

#[test]
fn native_capabilities_match_the_interpreter() {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap();
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tv-native-caps-{}-{}", std::process::id(), n));
    fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("data.csv");
    fs::write(&csv, "id\n1\n").unwrap();
    let src = format!(
        r#"
type Row:
    id: Int

fn read():
    let t: Table[Row] = read_csv("{csv}")
    t.len()
"#,
        csv = csv.display()
    );
    let program = hir(&src);
    let want =
        telvax_runtime::Interp::with_caps(program.clone(), false, telvax_runtime::Caps::NONE)
            .unwrap()
            .call("read", vec![])
            .unwrap_err()
            .to_string();
    assert!(want.contains("fs.read"), "{want}");

    unsafe { telvax_runtime::native_table::tv_nt_set_caps("none".as_ptr(), 4) };
    let json_path = serde_json::to_string(&csv.display().to_string()).unwrap();
    let args = format!("[{json_path}]");
    let schemas = serde_json::json!([{"name": "Row", "fields": [["id", "i64"]]}]).to_string();
    let out = unsafe {
        telvax_runtime::native_table::tv_nt_call(
            std::ptr::null(),
            std::ptr::null(),
            "read_csv".as_ptr(),
            8,
            args.as_ptr(),
            args.len(),
            schemas.as_ptr(),
            schemas.len(),
            "0".as_ptr(),
            1,
        )
    };
    assert!(out.is_null());
    let mut buf = vec![0u8; 512];
    let len = unsafe { telvax_runtime::native_table::tv_nt_error(buf.as_mut_ptr(), buf.len()) };
    let native = String::from_utf8_lossy(&buf[..len]).into_owned();
    unsafe { telvax_runtime::native_table::tv_nt_set_caps("all".as_ptr(), 3) };
    assert_eq!(
        native, want,
        "native capability error differs from the interpreter"
    );
}
