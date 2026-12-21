//! RFC 0034 script mode: bare assignments, implicit `?`, dynamic CSV and endpoint payloads.

use serde_json::json;
use telvax_runtime::{Interp, Value};

fn load(src: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).expect("globals should initialise")
}

fn run(src: &str, f: &str) -> Value {
    load(src)
        .call(f, vec![])
        .unwrap_or_else(|e| panic!("runtime error: {e}"))
}

fn scratch(name: &str) -> String {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("telvax-script-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    dir.join(format!("{n}-{name}"))
        .to_string_lossy()
        .into_owned()
}

/// A Windows path inside a Telvax text literal needs its backslashes doubled.
fn tvx_path(path: &str) -> String {
    path.replace('\\', "\\\\")
}

#[test]
fn implicit_propagation_unwraps_success() {
    let v = run(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(7)

fn outer() -> Result[Int, Text]:
    x = inner()
    Ok(x + 1)
"#,
        "outer",
    );
    match v {
        Value::Ok(inner) => assert_eq!(inner.to_json(), json!(8)),
        other => panic!("expected Ok(8), got {other:?}"),
    }
}

#[test]
fn implicit_propagation_propagates_the_original_error() {
    let v = run(
        r#"
fn inner() -> Result[Int, Text]:
    Err("boom")

fn middle() -> Result[Int, Text]:
    x = inner()
    Ok(x)

fn outer() -> Result[Int, Text]:
    y = middle()
    Ok(y)
"#,
        "outer",
    );
    match v {
        Value::Err(e) => assert_eq!(e.to_json(), json!("boom")),
        other => panic!("expected propagated Err, got {other:?}"),
    }
}

#[test]
fn implicit_propagation_in_nested_calls() {
    let v = run(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(3)

fn use_it(x: Int) -> Int:
    x * 2

fn outer() -> Result[Int, Text]:
    z = use_it(inner())
    Ok(z)
"#,
        "outer",
    );
    match v {
        Value::Ok(inner) => assert_eq!(inner.to_json(), json!(6)),
        other => panic!("expected Ok(6), got {other:?}"),
    }
}

#[test]
fn dynamic_csv_rows_and_column() {
    let path = scratch("fruit.csv");
    std::fs::write(&path, "file,label\na.png,apple\nb.png,pear\n").unwrap();
    let path_lit = tvx_path(&path);
    let src = format!(
        r#"
fn f() -> Result:
    fr = frame.read_csv("{path_lit}")
    labels = fr.column("label")
    rows = fr.rows()
    Ok((labels, rows))
"#
    );
    let v = run(&src, "f");
    let Value::Ok(result) = v else {
        panic!("expected Ok, got {v:?}")
    };
    let Value::Tuple(items) = *result else {
        panic!("expected tuple, got {result:?}")
    };
    let Value::Vec(labels) = &items[0] else {
        panic!("expected labels list, got {:?}", items[0])
    };
    let snapshot = labels.snapshot();
    assert_eq!(snapshot[0].to_json(), json!("apple"));
    assert_eq!(snapshot[1].to_json(), json!("pear"));
    let Value::Vec(rows) = &items[1] else {
        panic!("expected rows list, got {:?}", items[1])
    };
    assert_eq!(
        rows.snapshot()[0].to_json(),
        json!({"file": "a.png", "label": "apple"})
    );
}

#[test]
fn dynamic_csv_missing_column_names_the_available_ones() {
    let path = scratch("cols.csv");
    std::fs::write(&path, "a,b\n1,2\n").unwrap();
    let path_lit = tvx_path(&path);
    let src = format!(
        r#"
fn f() -> Result:
    fr = frame.read_csv("{path_lit}")
    fr.column("missing")
    Ok(())
"#
    );
    let err = load(&src).call("f", vec![]).unwrap_err().to_string();
    assert!(err.contains("a, b"), "{err}");
}

// #587: a CSV whose first line is data, not a header, is rejected at read time with the
// expected columns and the row that was mistaken for a header.
#[test]
fn dynamic_csv_missing_header_names_the_expected_columns() {
    let path = scratch("no-header.csv");
    std::fs::write(
        &path,
        "data/train/apple_00.png,apple\ndata/train/pear_00.png,pear\n",
    )
    .unwrap();
    let path_lit = tvx_path(&path);
    let src = format!(
        r#"
fn f() -> Result[Text, Text]:
    fr = frame.read_csv("{path_lit}", ["file", "label"])
    Ok(fr.rows()[0].get("file").unwrap().as_text().unwrap())
"#
    );
    let v = load(&src).call("f", vec![]).unwrap();
    let Value::Err(err) = v else {
        panic!("expected the read to fail with an Err, got {v:?}")
    };
    let Value::Str(err) = *err else {
        panic!("expected a text error, got {err:?}")
    };
    let err = err.to_string();
    assert!(
        err.contains("expected a header row with columns file,label"),
        "{err}"
    );
    assert!(err.contains("data/train/apple_00.png,apple"), "{err}");
    assert!(!err.contains("unwrap"), "{err}");
}

#[test]
fn dynamic_csv_with_expected_columns_reads_normally() {
    let path = scratch("with-header.csv");
    std::fs::write(&path, "file,label\na.png,apple\nb.png,pear\n").unwrap();
    let path_lit = tvx_path(&path);
    let src = format!(
        r#"
fn f() -> Result[Text, Text]:
    fr = frame.read_csv("{path_lit}", ["file", "label"])
    Ok(fr.column("label")[1].as_text().unwrap())
"#
    );
    assert_eq!(run(&src, "f").to_json(), json!("pear"));
}

#[test]
fn dynamic_endpoint_payload_reads_a_field() {
    let i = load(
        r#"
@endpoint(POST, "/predict")
fn predict(req):
    Ok(req.path)
"#,
    );
    let out = i
        .call_endpoint("predict", &json!({"path": "a.png"}))
        .unwrap();
    assert_eq!(out, json!("a.png"));
}

#[test]
fn json_stringify_accepts_map_and_dynamic_json() {
    let map = run(
        r#"
fn f() -> Result:
    m = {"a": 1}
    Ok(json.stringify(m))
"#,
        "f",
    );
    match map {
        Value::Ok(v) => assert_eq!(&*str_of(&v), "{\"a\":1}"),
        other => panic!("expected Ok, got {other:?}"),
    }

    let i = load(
        r#"
@endpoint(POST, "/stringify")
fn stringify(req):
    Ok(json.stringify(req))
"#,
    );
    let out = i.call_endpoint("stringify", &json!({"b": 2})).unwrap();
    assert_eq!(out, json!("{\"b\":2}"));
}

fn str_of(v: &Value) -> std::sync::Arc<str> {
    match v {
        Value::Str(s) => s.clone(),
        other => panic!("expected Text, got {other:?}"),
    }
}

#[test]
fn model_save_and_load_roundtrip() {
    let path = scratch("head.tvmodel");
    let path_lit = tvx_path(&path);
    let src = format!(
        r#"
fn f() -> Result:
    std.model.save([1.0, 2.0], "{path_lit}")
    let m: Result[List[Float], Text] = model.load("{path_lit}")
    Ok(m?)
"#
    );
    let v = run(&src, "f");
    let Value::Ok(m) = v else {
        panic!("expected Ok, got {v:?}")
    };
    assert_eq!(m.to_json(), json!([1.0, 2.0]));
}
