//! `std.frame.from_image_dir` (RFC 0045): labels come from class folders, files are sorted, and
//! `classes` / `limit` decide which rows a program sees. No image is decoded here.

use telvax_runtime::{Caps, Interp, Value};

const PROGRAM: &str = r#"
fn load(path: Text) -> Result[Frame, Text]:
    return std.frame.from_image_dir(path)

fn filtered(path: Text, classes: List[Text], limit: Int) -> Result[Frame, Text]:
    return std.frame.from_image_dir(path, classes, limit)

fn columns(f: Frame) -> List[Text]:
    return std.frame.columns(f)

fn labels(f: Frame) -> List[Text]:
    out = []
    for v in f.column("label"):
        out.push(v.as_text().unwrap())
    out

fn files(f: Frame) -> List[Text]:
    out = []
    for v in f.column("file"):
        out.push(v.as_text().unwrap())
    out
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
    Interp::with_caps(hir, false, Caps::ALL).expect("globals should initialise")
}

fn texts(v: Value) -> Vec<String> {
    match v {
        Value::Vec(xs) => xs
            .snapshot()
            .into_iter()
            .map(|x| match x {
                Value::Str(s) => s.to_string(),
                other => panic!("expected Text, found {other:?}"),
            })
            .collect(),
        other => panic!("expected a list, found {other:?}"),
    }
}

fn unwrap(v: Value) -> Value {
    match v {
        Value::Ok(v) => *v,
        Value::Err(e) => panic!("unexpected Err: {e:?}"),
        other => panic!("expected a Result, found {other:?}"),
    }
}

fn error_text(v: Value) -> String {
    match v {
        Value::Err(e) => e.to_string(),
        other => panic!("expected an Err, found {other:?}"),
    }
}

fn dataset(tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!("telvax-image-dir-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for class in ["apple", "banana", "grape"] {
        std::fs::create_dir_all(dir.join(class)).unwrap();
    }
    for name in ["2.jpg", "1.jpg", "10.png", "notes.txt"] {
        std::fs::write(dir.join("apple").join(name), b"not an image").unwrap();
    }
    std::fs::write(dir.join("banana").join("1.JPEG"), b"not an image").unwrap();
    dir.to_string_lossy().into_owned()
}

#[test]
fn labels_are_folder_names_and_files_are_sorted() {
    let i = interp();
    let dir = dataset("all");
    let frame = unwrap(
        i.call("load", vec![Value::str(dir.as_str())])
            .expect("call"),
    );
    assert_eq!(
        texts(i.call("columns", vec![frame.clone()]).unwrap()),
        ["file", "label"]
    );
    assert_eq!(
        texts(i.call("labels", vec![frame.clone()]).unwrap()),
        ["apple", "apple", "apple", "banana"]
    );
    assert_eq!(
        texts(i.call("files", vec![frame]).unwrap()),
        [
            format!("{dir}/apple/1.jpg"),
            format!("{dir}/apple/10.png"),
            format!("{dir}/apple/2.jpg"),
            format!("{dir}/banana/1.JPEG"),
        ]
    );
}

#[test]
fn classes_and_limit_filter_the_rows() {
    let i = interp();
    let dir = dataset("filtered");
    let classes = Value::vec(vec![
        Value::str("banana"),
        Value::str("apple"),
        Value::str("grape"),
    ]);
    let frame = unwrap(
        i.call(
            "filtered",
            vec![Value::str(dir.as_str()), classes, Value::Int(1)],
        )
        .expect("call"),
    );
    assert_eq!(
        texts(i.call("labels", vec![frame.clone()]).unwrap()),
        ["banana", "apple"]
    );
    assert_eq!(
        texts(i.call("files", vec![frame]).unwrap()),
        [format!("{dir}/banana/1.JPEG"), format!("{dir}/apple/1.jpg")]
    );
}

#[test]
fn bad_paths_classes_and_limits_are_errors() {
    let i = interp();
    let dir = dataset("errors");
    let missing = i
        .call("load", vec![Value::str(format!("{dir}/none"))])
        .unwrap();
    assert!(error_text(missing).contains("is not a directory"));

    let classes = Value::vec(vec![Value::str("kiwi")]);
    let missing_class = i
        .call(
            "filtered",
            vec![Value::str(dir.as_str()), classes, Value::Int(0)],
        )
        .unwrap();
    assert!(error_text(missing_class).contains("class `kiwi`"));

    let bad_limit = i
        .call(
            "filtered",
            vec![Value::str(dir.as_str()), Value::vec(vec![]), Value::Int(-1)],
        )
        .unwrap();
    assert!(error_text(bad_limit).contains("limit is 0"));

    let flat = std::env::temp_dir().join(format!("telvax-image-flat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&flat);
    std::fs::create_dir_all(&flat).unwrap();
    std::fs::write(flat.join("apple.jpg"), b"not an image").unwrap();
    let flat_err = i
        .call(
            "load",
            vec![Value::str(flat.to_string_lossy().into_owned())],
        )
        .unwrap();
    assert!(error_text(flat_err).contains("has no class folders"));
}
