//! RFC 0056: full light-syntax inference (defaults, call sites, Parquet footer schema,
//! canonical feature SQL and structural records).

use std::fs::File;
use std::sync::Arc;

use telvax_hir::{Prim, Ty, hir, lower};

fn check(src: &str) -> (hir::Program, Vec<String>) {
    let (program, perrs) = telvax_parser::parse(src);
    let Some(program) = program else {
        panic!("parse errors: {perrs:#?}");
    };
    let (hir, diags) = lower(&program);
    (hir, diags.into_iter().map(|d| d.message).collect())
}

fn assert_clean(src: &str) -> hir::Program {
    let (hir, errs) = check(src);
    assert!(errs.is_empty(), "unexpected errors: {errs:#?}");
    hir
}

fn errors(src: &str) -> Vec<String> {
    check(src).1
}

fn has(errs: &[String], code: &str) -> bool {
    errs.iter().any(|e| e.contains(code))
}

/// Writes a Parquet file with only a footer (no row groups), enough for check-time schema
/// inference. `schema` is a Parquet message type.
fn footer_parquet(name: &str, schema: &str) -> String {
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    let path =
        std::env::temp_dir().join(format!("tvx-rfc0056-{name}-{}.parquet", std::process::id()));
    let schema = Arc::new(parse_message_type(schema).unwrap());
    let file = File::create(&path).unwrap();
    let writer =
        SerializedFileWriter::new(file, schema, WriterProperties::builder().build().into())
            .unwrap();
    writer.close().unwrap();
    path.to_string_lossy().replace('\\', "/")
}

const FIXTURE_SCHEMA: &str = "message schema {
    OPTIONAL INT64 row_idx;
    OPTIONAL INT64 transaction_id;
    OPTIONAL INT64 customer_id;
    OPTIONAL INT64 merchant_id;
    OPTIONAL DOUBLE amount;
    OPTIONAL INT64 transaction_timestamp;
    OPTIONAL BINARY country_code (UTF8);
    OPTIONAL BINARY payment_method (UTF8);
    OPTIONAL INT64 device_id;
    OPTIONAL BOOLEAN is_fraud;
}";

const CANONICAL_QUERY: &str = "WITH cleaned AS (SELECT * FROM t WHERE amount IS NOT NULL AND amount > 0 AND country_code IS NOT NULL), ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY row_idx) AS rn FROM cleaned), dedup AS (SELECT * FROM ranked WHERE rn = 1), stats AS (SELECT AVG(amount) AS mean_amount, STDDEV_POP(amount) AS std_amount FROM dedup), cust AS (SELECT customer_id, COUNT(*)::DOUBLE AS customer_count, AVG(amount) AS customer_amount_mean FROM dedup GROUP BY customer_id), merch AS (SELECT merchant_id, COUNT(*)::DOUBLE AS merchant_count FROM dedup GROUP BY merchant_id) SELECT LN(d.amount + 1.0) AS log_amount, CAST(FLOOR(d.transaction_timestamp / 3600.0) AS BIGINT) % 24 AS hour, CASE WHEN d.country_code IN ('NG','RU') THEN 1.0 ELSE 0.0 END AS is_risk_country, CASE WHEN d.payment_method = 'crypto' THEN 1.0 ELSE 0.0 END AS is_crypto, CASE WHEN d.device_id IS NOT NULL AND d.device_id > 300000 THEN 1.0 ELSE 0.0 END AS is_new_device, c.customer_count, c.customer_amount_mean, m.merchant_count, (d.amount - s.mean_amount) / s.std_amount AS amount_z, d.is_fraud FROM dedup d CROSS JOIN stats s LEFT JOIN cust c ON d.customer_id = c.customer_id LEFT JOIN merch m ON d.merchant_id = m.merchant_id ORDER BY d.row_idx";

#[test]
fn defaults_constrain_omitted_parameter_types() {
    let hir = assert_clean(
        r#"
fn main(path = "data.parquet", epochs = 20, rate = 0.01, verbose = False, out = ""):
    let s = str(epochs) + path + str(rate) + str(verbose) + out
    s
"#,
    );
    let main = hir.fns.iter().find(|f| f.name == "main").unwrap();
    let types: Vec<_> = main.params.iter().map(|p| p.ty.clone()).collect();
    assert_eq!(
        types,
        vec![
            Ty::str(),
            Ty::Prim(Prim::I64),
            Ty::Prim(Prim::F64),
            Ty::bool(),
            Ty::str(),
        ]
    );
    assert_eq!(main.ret, Ty::str());
    assert_eq!(main.defaults.len(), 5);
}

#[test]
fn integer_literal_defaulting_is_scoped_to_inferred_contexts() {
    let hir = assert_clean(
        r#"
fn to_int(b):
    if b:
        return 1
    return 0

fn annotated(x: i32):
    let n = 20
    n
"#,
    );
    let to_int = hir.fns.iter().find(|f| f.name == "to_int").unwrap();
    assert_eq!(to_int.ret, Ty::Prim(Prim::I64));
    let annotated = hir.fns.iter().find(|f| f.name == "annotated").unwrap();
    assert_eq!(annotated.ret, Ty::Prim(Prim::I32));
}

#[test]
fn call_sites_unify_parameters_and_returns_in_source_order() {
    let hir = assert_clean(
        r#"
fn caller(n = 1):
    let a = use_it([1.0, 2.0, 3.0])
    let b = first_of(["x", "y"])
    str(a) + b + str(n)

fn use_it(xs):
    std.iter.len(xs)

fn first_of(xs):
    xs[0]
"#,
    );
    let f = hir.fns.iter().find(|f| f.name == "use_it").unwrap();
    assert_eq!(f.params[0].ty, Ty::Vec(Box::new(Ty::Prim(Prim::F64))));
    let g = hir.fns.iter().find(|f| f.name == "first_of").unwrap();
    assert_eq!(g.params[0].ty, Ty::Vec(Box::new(Ty::str())));
    assert_eq!(g.ret, Ty::str());
}

#[test]
fn unresolved_parameter_and_conflicting_call_sites_have_named_diagnostics() {
    let e = errors("fn f(x):\n    x\n");
    assert!(has(&e, "E-INFER-PARAM"), "{e:?}");

    let e = errors(
        r#"
fn to_label(b):
    if b:
        return 1
    return 0

fn takes(xs):
    std.bytes.from_floats(xs)

fn main(n = 1):
    takes([1.0, 2.0])
    takes(iter.map(range(0, 2), i => to_label(True)))
    n
"#,
    );
    assert!(has(&e, "E-INFER-AMBIGUOUS"), "{e:?}");

    let e = errors(
        r#"
fn main(n = 20):
    let s: Text = n
    s
"#,
    );
    assert!(has(&e, "E-INFER-DEFAULT"), "{e:?}");
}

#[test]
fn literal_parquet_and_canonical_sql_infer_their_row_types() {
    let path = footer_parquet("canonical", FIXTURE_SCHEMA);
    let src = format!(
        r#"
fn to_label(b):
    if b:
        return 1
    return 0

fn auc_of(pairs) -> Float:
    var sorted = pairs
    iter.sort_by_key(sorted, x => x.p)
    let n = int(iter.len(sorted))
    let pos = int(iter.sum(iter.map(sorted, x => x.y)))
    let neg = n - pos
    if pos == 0 or neg == 0:
        return 0.5
    return float(pos) / float(pos * neg + n)

fn main(path = "{path}", epochs = 20, out = ""):
    let t = table.read_parquet(path)
    let query = "{CANONICAL_QUERY}"
    let f = table.sql(t, query)
    let rows = table.to_rows(f)
    let pairs = iter.map(iter.enumerate(rows), e => Pair(p: e.1.amount_z, y: to_label(e.1.is_fraud)))
    let auc = auc_of(pairs)
    str(auc) + str(epochs) + out
"#
    );
    let hir = assert_clean(&src);
    std::fs::remove_file(&path).ok();

    let main = hir.fns.iter().find(|f| f.name == "main").unwrap();
    let t = main
        .body
        .stmts
        .iter()
        .find_map(|s| match s {
            hir::Stmt::Let { local, .. } if local.name == "t" => Some(local.ty.clone()),
            _ => None,
        })
        .unwrap();
    let Ty::Table(tx) = t else {
        panic!("{t:?}");
    };
    assert_eq!(
        hir.structs
            .iter()
            .find(|s| s.name == tx)
            .unwrap()
            .fields
            .len(),
        10
    );

    let f = main
        .body
        .stmts
        .iter()
        .find_map(|s| match s {
            hir::Stmt::Let { local, .. } if local.name == "f" => Some(local.ty.clone()),
            _ => None,
        })
        .unwrap();
    let Ty::Table(feature) = f else {
        panic!("{f:?}");
    };
    assert_eq!(
        hir.structs
            .iter()
            .find(|s| s.name == feature)
            .unwrap()
            .fields,
        vec![
            ("log_amount".into(), Ty::Prim(Prim::F64)),
            ("hour".into(), Ty::Prim(Prim::F64)),
            ("is_risk_country".into(), Ty::Prim(Prim::F64)),
            ("is_crypto".into(), Ty::Prim(Prim::F64)),
            ("is_new_device".into(), Ty::Prim(Prim::F64)),
            ("customer_count".into(), Ty::Prim(Prim::F64)),
            ("customer_amount_mean".into(), Ty::Prim(Prim::F64)),
            ("merchant_count".into(), Ty::Prim(Prim::F64)),
            ("amount_z".into(), Ty::Prim(Prim::F64)),
            ("is_fraud".into(), Ty::Prim(Prim::Bool)),
        ]
    );

    let pair = hir.structs.iter().find(|s| s.name == "Pair").unwrap();
    assert_eq!(
        pair.fields,
        vec![
            ("p".into(), Ty::Prim(Prim::F64)),
            ("y".into(), Ty::Prim(Prim::I64)),
        ]
    );
    let auc_of = hir.fns.iter().find(|f| f.name == "auc_of").unwrap();
    assert_eq!(
        auc_of.params[0].ty,
        Ty::Vec(Box::new(Ty::Struct("Pair".into())))
    );
}

#[test]
fn parquet_path_and_unsupported_column_errors_are_named() {
    let e = errors(
        r#"
fn main(path = "/nonexistent/telvax-check-fixture.parquet", epochs = 20, out = ""):
    let t = table.read_parquet(path)
    let rows = table.to_rows(t)
    str(rows)
"#,
    );
    assert!(has(&e, "E-PARQUET-PATH"), "{e:?}");

    let path = footer_parquet(
        "decimal",
        "message schema {
            REQUIRED INT64 id;
            OPTIONAL INT64 fee (DECIMAL(10, 2));
        }",
    );
    let e = errors(&format!(
        "fn main():\n    let t = table.read_parquet(\"{path}\")\n    str(t)\n"
    ));
    std::fs::remove_file(&path).ok();
    assert!(has(&e, "E-PARQUET-TYPE"), "{e:?}");

    let e = errors("fn main(p: Text):\n    let t = table.read_parquet(p)\n    str(t)\n");
    assert!(has(&e, "E-PARQUET-PATH"), "{e:?}");
}

#[test]
fn non_canonical_sql_requires_an_annotation() {
    let e = errors(
        r#"
fn main():
    let f = table.sql(t, "WITH c AS (SELECT * FROM t) SELECT * FROM c")
    str(f)
"#,
    );
    assert!(has(&e, "E-SQL-SCHEMA"), "{e:?}");
}

#[test]
fn unannotated_tensor_from_vec_infers_its_shape() {
    let hir = assert_clean(
        r#"
fn main(n = 20, out = ""):
    let rows = iter.map(range(0, n), i => [1.0, 2.0, 3.0])
    let flat = iter.flat_map(rows, r => r)
    let t = tensor.from_vec(flat)
    let v = tensor.from_vec([1.0, 2.0, 3.0])
    str(t) + str(v) + out
"#,
    );
    let main = &hir.fns[0];
    let shapes: Vec<_> = main
        .body
        .stmts
        .iter()
        .filter_map(|s| match s {
            hir::Stmt::Let { local, .. } if local.name == "t" || local.name == "v" => {
                Some(local.ty.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        shapes,
        vec![
            Ty::Tensor {
                elem: Box::new(Ty::Prim(Prim::F64)),
                shape: vec![telvax_hir::Dim::Named("N".into()), telvax_hir::Dim::Lit(3)],
            },
            Ty::Tensor {
                elem: Box::new(Ty::Prim(Prim::F64)),
                shape: vec![telvax_hir::Dim::Named("N".into())],
            },
        ]
    );
}

#[test]
fn lazy_and_batch_readers_infer_their_schemas() {
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};

    let pq = footer_parquet(
        "readers",
        "message schema { OPTIONAL INT64 id; OPTIONAL DOUBLE score; }",
    );
    let csv = format!(
        "{}/../../examples/dataframe/sales.csv",
        env!("CARGO_MANIFEST_DIR").replace('\\', "/")
    );
    let csv = csv.as_str();
    let ipc_path = std::env::temp_dir().join(format!("tvx-rfc0060-{}.feather", std::process::id()));
    {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score", DataType::Float64, false),
        ]);
        let file = File::create(&ipc_path).unwrap();
        let mut writer = FileWriter::try_new(file, &schema).unwrap();
        writer.finish().unwrap();
    }
    let ipc = ipc_path.to_string_lossy().replace('\\', "/");
    let src = format!(
        r#"
fn main():
    a = table.lazy_parquet("{pq}", 65536)
    b = table.read_parquet_batches("{pq}", 100000)
    c = table.lazy_csv("{csv}", 65536)
    d = table.read_csv_batches("{csv}", 100000)
    e = table.read_ipc_batches("{ipc}", 100000)
    print(a.len() + b.len() + c.len() + d.len() + e.len())
"#
    );
    let hir = assert_clean(&src);
    let main = hir.fns.iter().find(|f| f.name == "main").unwrap();
    fn locals_in(e: &hir::Expr, out: &mut Vec<(String, Ty)>) {
        match &e.kind {
            hir::ExprKind::Block(b) => {
                for s in &b.stmts {
                    match s {
                        hir::Stmt::Let { local, init: _ } => {
                            out.push((local.name.clone(), local.ty.clone()))
                        }
                        hir::Stmt::Expr(x) => locals_in(x, out),
                    }
                }
                if let Some(tail) = &b.tail {
                    locals_in(tail, out);
                }
            }
            hir::ExprKind::Call { callee, args } => {
                locals_in(callee, out);
                for a in args {
                    locals_in(a, out);
                }
            }
            _ => {}
        }
    }
    let mut inferred = Vec::new();
    locals_in(
        &hir::Expr {
            kind: hir::ExprKind::Block(main.body.clone()),
            ty: Ty::Unit,
            span: main.span.clone(),
        },
        &mut inferred,
    );
    let inferred: Vec<Ty> = inferred
        .into_iter()
        .filter(|(n, _)| "abcde".contains(n.as_str()))
        .map(|(_, t)| t)
        .collect();
    assert_eq!(inferred.len(), 5);
    assert!(matches!(inferred[0], Ty::Table(_)));
    assert!(matches!(inferred[1], Ty::Vec(_)));
    assert!(matches!(inferred[2], Ty::Table(_)));
    assert!(matches!(inferred[3], Ty::Vec(_)));
    assert!(matches!(inferred[4], Ty::Vec(_)));
    std::fs::remove_file(&pq).ok();
    std::fs::remove_file(&ipc_path).ok();
}
