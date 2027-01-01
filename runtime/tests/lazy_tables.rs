//! Lazy tables: the same row type and semantics as the eager reader, with batches decoded only
//! when a result is asked for. See RFC 0042 (telvax/rfcs#42) and telvax/telvax#483.

use std::sync::atomic::{AtomicUsize, Ordering};

use telvax_runtime::{Interp, Value, set_lazy_byte_budget};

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

fn call(i: &Interp, f: &str, args: Vec<Value>) -> Value {
    i.call(f, args)
        .unwrap_or_else(|e| panic!("{f}: runtime error: {e}"))
}

fn text(v: Value) -> Vec<String> {
    let Value::Vec(rows) = v else {
        panic!("expected a List, got {v:?}");
    };
    rows.snapshot().iter().map(ToString::to_string).collect()
}

fn int(v: Value) -> i64 {
    let Value::Int(n) = v else {
        panic!("expected an Int, got {v:?}");
    };
    n
}

fn scratch(name: &str) -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("telvax-lazy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{n}-{name}"))
        .to_string_lossy()
        .into_owned()
}

const SRC: &str = r#"
type Row:
    id: Int
    region: Text
    price: f64
    when: Date?
    at: Timestamp?

fn eager(path: Text) -> Table[Row]:
    std.table.read_csv(path)

fn lazy(path: Text) -> Table[Row]:
    std.table.lazy_csv(path, 64)

fn lazy_pq(path: Text) -> Table[Row]:
    std.table.lazy_parquet(path, 64)

fn save_pq(t: Table[Row], path: Text):
    std.table.write_parquet(t, path)

fn rows(t: Table[Row]) -> List[Row]:
    t.to_rows()

fn names(t: Table[Row]) -> List[Row]:
    t.filter(r => r.region == "north").take(2).to_rows()

fn changed(t: Table[Row]) -> List[Row]:
    t.filter(r => r.id > 1).map(r => Row(id: r.id + 10, region: r.region, price: r.price * 2.0, when: r.when, at: r.at)).take(1).to_rows()

fn take_rows(t: Table[Row]) -> Table[Row]:
    t.take(10)

fn count(t: Table[Row]) -> u64:
    std.table.len(t)

fn take_count(t: Table[Row]) -> u64:
    t.take(2).len()

fn collect(t: Table[Row]) -> Table[Row]:
    std.table.collect(t)

fn reused(t: Table[Row]) -> (u64, List[Row]):
    (t.len(), t.to_rows())

fn head_of(t: Table[Row]) -> Table[Row]:
    t.head(1)
"#;

fn small() -> String {
    let path = scratch("small.csv");
    std::fs::write(
        &path,
        "id,region,price,when,at\n1,north,10.5,2026-01-01,2026-01-01T08:30:00Z\n2,south,20.0,,\n3,north,30.0,2026-03-02,2026-03-02T23:59:59Z\n",
    )
    .unwrap();
    path
}

#[test]
fn lazy_csv_matches_eager_for_nulls_dates_and_timestamps() {
    let i = load(SRC);
    let path = small();
    let eager = call(&i, "eager", vec![Value::str(path.as_str())]);
    let lazy = call(&i, "lazy", vec![Value::str(path.as_str())]);
    assert!(matches!(lazy, Value::LazyTable(_)));
    assert_eq!(
        text(call(&i, "rows", vec![eager])),
        text(call(&i, "rows", vec![lazy]))
    );
}

#[test]
fn transform_chains_are_lazy_and_keep_the_row_type() {
    let i = load(SRC);
    let path = small();
    let eager = call(&i, "eager", vec![Value::str(path.as_str())]);
    let lazy = call(&i, "lazy", vec![Value::str(path.as_str())]);
    let want = text(call(&i, "names", vec![eager]));
    assert_eq!(want.len(), 2, "{want:?}");
    assert!(
        want[0].contains("north") && want[0].contains("2026-01-01"),
        "{want:?}"
    );
    assert_eq!(text(call(&i, "names", vec![lazy.clone()])), want);
    // The receiver is unchanged by a transform: it can be read again.
    assert_eq!(text(call(&i, "rows", vec![lazy.clone()])).len(), 3);
    let changed = text(call(&i, "changed", vec![lazy]));
    assert_eq!(changed.len(), 1, "{changed:?}");
    assert!(
        changed[0].contains("id=12") && changed[0].contains("40.0"),
        "{changed:?}"
    );
}

#[test]
fn collection_and_other_operations_force_the_stream() {
    let i = load(SRC);
    let path = small();
    let lazy = call(&i, "lazy", vec![Value::str(path.as_str())]);
    assert_eq!(text(call(&i, "rows", vec![lazy.clone()])).len(), 3);
    let Value::Table(t) = call(&i, "collect", vec![lazy.clone()]) else {
        panic!("collect should give an eager table");
    };
    assert_eq!(t.rows(), 3);
    let Value::Table(h) = call(&i, "head_of", vec![lazy]) else {
        panic!("head forces the stream");
    };
    assert_eq!(h.rows(), 1);
}

#[test]
fn len_streams_without_materialising_rows() {
    let i = load(SRC);
    let path = small();
    let lazy = call(&i, "lazy", vec![Value::str(path.as_str())]);
    assert_eq!(int(call(&i, "count", vec![lazy.clone()])), 3);
    assert_eq!(int(call(&i, "take_count", vec![lazy.clone()])), 2);
    let Value::Tuple(parts) = call(&i, "reused", vec![lazy]) else {
        panic!();
    };
    assert_eq!(int(parts[0].clone()), 3);
    assert_eq!(text(parts[1].clone()).len(), 3);
}

#[test]
fn lazy_parquet_matches_eager() {
    let i = load(SRC);
    let path = small();
    let pq = scratch("small.parquet");
    let eager = call(&i, "eager", vec![Value::str(path.as_str())]);
    call(&i, "save_pq", vec![eager.clone(), Value::str(pq.as_str())]);
    let lazy = call(&i, "lazy_pq", vec![Value::str(pq.as_str())]);
    assert_eq!(
        text(call(&i, "rows", vec![eager])),
        text(call(&i, "rows", vec![lazy]))
    );
}

#[test]
fn a_file_larger_than_the_budget_only_reads_the_batches_it_needs() {
    set_lazy_byte_budget(None);
    let i = load(SRC);
    let path = scratch("large.csv");
    let mut csv = String::from("id,region,price,when,at\n");
    for n in 0..20_000 {
        csv.push_str(&format!("{n},north,1.5,2026-01-01,2026-01-01T08:30:00Z\n"));
    }
    std::fs::write(&path, csv).unwrap();
    let arg = Value::str(path.as_str());

    // 16 KiB is far less than the whole file: a bounded take reads only its first batch.
    set_lazy_byte_budget(Some(16 * 1024));
    let lazy = call(&i, "lazy", vec![arg]);
    let bounded = call(&i, "take_rows", vec![lazy.clone()]);
    assert_eq!(text(call(&i, "rows", vec![bounded])).len(), 10);
    assert_eq!(int(call(&i, "take_count", vec![lazy.clone()])), 2);
    let err = i.call("collect", vec![lazy]).unwrap_err().to_string();
    assert!(err.contains("memory budget exceeded"), "{err}");
    set_lazy_byte_budget(None);
}
