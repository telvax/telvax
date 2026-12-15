//! The dynamic, pandas-like mode: a CSV profiled with `describe().to_json()` and no row type.

use std::sync::Mutex;

use serde_json::{Value as Json, json};
use telvax_runtime::{Interp, Value};

// `read_csv("data.csv")` and `to_json("profile.json")` are relative to the working directory, so
// keep the one test that changes it in this binary behind a lock.
static CWD: Mutex<()> = Mutex::new(());

const ACCEPTANCE: &str = r#"fn main():
    let df = read_csv("data.csv")
    df.describe().to_json("profile.json")
"#;

const CSV: &str = "id,name,city,score\n1,alice,NY,3.5\n2,bob,,4.0\n3,alice,LA,\n4,carol,NY,5.25\n";

#[test]
fn acceptance_program_profiles_a_csv_like_pandas() {
    let _lock = CWD.lock().unwrap();
    let dir = std::env::temp_dir().join(format!("telvax-frame-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("data.csv"), CSV).unwrap();
    let profile = dir.join("profile.json");
    let _ = std::fs::remove_file(&profile);

    let prev = std::env::current_dir().unwrap();
    std::env::set_current_dir(&dir).unwrap();
    let (ast, perrs) = telvax_parser::parse(ACCEPTANCE);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    let interp = Interp::new(hir).expect("globals should initialise");
    let result = interp.call("main", vec![]);
    std::env::set_current_dir(prev).unwrap();
    assert!(result.is_ok(), "run: {}", result.unwrap_err());
    assert!(matches!(result.unwrap(), Value::Unit));

    let written = std::fs::read_to_string(&profile).expect("profile.json should be written");
    let got: Json = serde_json::from_str(&written).unwrap();
    assert_eq!(
        got,
        json!([
            {"column": "id", "rows": 4, "nulls": 0, "unique": ["1", "2", "3", "4"]},
            {"column": "name", "rows": 4, "nulls": 0, "unique": ["alice", "bob", "carol"]},
            {"column": "city", "rows": 4, "nulls": 1, "unique": ["LA", "NY"]},
            {"column": "score", "rows": 4, "nulls": 1, "unique": ["3.5", "4.0", "5.25"]},
        ])
    );
    // Pretty JSON: two-space indentation and a trailing new line is not required.
    assert!(
        written.contains("\n  {\n    \"column\": \"id\""),
        "{written}"
    );
    let _ = std::fs::remove_file(&profile);
}
