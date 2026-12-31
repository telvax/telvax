//! Coverage for SQL window functions (#704) and list-typed / exploded table columns (#704, #709).

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, ListArray};
use arrow::datatypes::{DataType, Field};
use arrow::record_batch::RecordBatch;
use telvax_runtime::{Interp, Value};

const SRC: &str = r#"
type ItemRow:
    id: Int
    tags: List[Int]

type FlatRow:
    id: Int
    tag: Int

type LagRow:
    id: Int
    prev: Int?

fn exploded(t: Table[ItemRow]) -> Table[FlatRow]:
    std.table.explode(t, "tags")

fn exploded_outer(t: Table[ItemRow]) -> Table[FlatRow]:
    std.table.explode_outer(t, "tags")

fn lagged(t: Table[ItemRow]) -> Table[LagRow]:
    std.table.sql(t, "SELECT id, LAG(id, 1) OVER (ORDER BY id) AS prev FROM t")
"#;

fn load() -> Interp {
    let (ast, perrs) = telvax_parser::parse(SRC);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.is_empty(), "check: {diags:?}");
    Interp::new(hir).expect("globals should initialise")
}

fn items() -> Value {
    let ids: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
    // three rows: [10, 20], [], [30]
    let list: ArrayRef = Arc::new(
        ListArray::try_new(
            Arc::new(Field::new("item", DataType::Int64, true)),
            arrow::buffer::OffsetBuffer::new(vec![0i32, 2, 2, 3].into()),
            Arc::new(Int64Array::from(vec![10i64, 20, 30])),
            None,
        )
        .unwrap(),
    );
    let schema = Arc::new(arrow::datatypes::Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tags", list.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![ids, list]).unwrap();
    Value::Table(Arc::new(telvax_runtime::TableVal::new(
        "ItemRow".into(),
        batch,
    )))
}

fn pairs(v: &Value) -> Vec<(i64, Option<i64>)> {
    let Value::Table(t) = v else {
        panic!("expected a Table")
    };
    (0..t.rows())
        .map(|i| {
            let Value::Struct(s) = t.row(i).unwrap() else {
                unreachable!()
            };
            let id = match &s.fields[0].1 {
                Value::Int(n) => *n,
                other => panic!("expected Int, got {other:?}"),
            };
            let tag = match &s.fields[1].1 {
                Value::Enum(e) if e.variant == "Some" => match e.fields.first() {
                    Some(Value::Int(n)) => Some(*n),
                    other => panic!("expected Int in Some, got {other:?}"),
                },
                Value::Enum(e) if e.variant == "None" => None,
                other => panic!("expected Int or None, got {other:?}"),
            };
            (id, tag)
        })
        .collect()
}

#[test]
fn explode_expands_list_column_and_outer_keeps_empty_rows() {
    let i = load();
    let t = items();
    assert_eq!(
        pairs(&i.call("exploded", vec![t.clone()]).unwrap()),
        vec![(1, Some(10)), (1, Some(20)), (3, Some(30))]
    );
    assert_eq!(
        pairs(&i.call("exploded_outer", vec![t]).unwrap()),
        vec![(1, Some(10)), (1, Some(20)), (2, None), (3, Some(30))]
    );
}

#[test]
fn sql_lag_window_over_ordered_rows() {
    let i = load();
    let out = i.call("lagged", vec![items()]).unwrap();
    let Value::Table(t) = &out else {
        panic!("expected a Table")
    };
    let got: Vec<(i64, Option<i64>)> = (0..t.rows())
        .map(|r| {
            let Value::Struct(s) = t.row(r).unwrap() else {
                unreachable!()
            };
            let id = match &s.fields[0].1 {
                Value::Int(n) => *n,
                other => panic!("{other:?}"),
            };
            let prev = match &s.fields[1].1 {
                Value::Enum(e) if e.variant == "Some" => match e.fields.first() {
                    Some(Value::Int(n)) => Some(*n),
                    other => panic!("expected Int in Some, got {other:?}"),
                },
                Value::Enum(e) if e.variant == "None" => None,
                other => panic!("{other:?}"),
            };
            (id, prev)
        })
        .collect();
    assert_eq!(got, vec![(1, None), (2, Some(1)), (3, Some(2))]);
}
