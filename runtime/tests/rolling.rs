//! Rolling windows, resampling and row shifts on typed tables.
//!
//! The expected numbers are pandas 3.1.2's on the same timestamps: `s.rolling("2D").sum()`,
//! `s.resample("1D").sum()` in UTC and after `tz_convert("America/New_York")`, `s.shift()`,
//! `s.diff()`, `s.cumsum()` and `s.rank(method="min")`. The DST change on 2026-03-08 in New
//! York is the point of the resample test: 04:00Z is still 23:00 on 03-07 there.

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

fn floats(i: &Interp, f: &str, t: &Value) -> Vec<Option<f64>> {
    let called = i
        .call(f, vec![t.clone()])
        .unwrap_or_else(|e| panic!("{f}: {e}"));
    match called {
        Value::Vec(v) => v
            .snapshot()
            .iter()
            .map(|x| match x {
                Value::Float(x) => Some(*x),
                Value::Enum(e) if e.name == "Option" => e.fields.first().map(|v| match v {
                    Value::Float(x) => *x,
                    Value::Int(x) => *x as f64,
                    other => panic!("expected a number, got {other:?}"),
                }),
                other => panic!("expected a number or Option, got {other:?}"),
            })
            .collect(),
        other => panic!("expected a list, got {other:?}"),
    }
}

const SRC: &str = r#"
type Tick:
    at: Timestamp
    v: Float?

fn ticks() -> Table[Tick]:
    std.table.from_rows([
        Tick(at: "2026-03-08T04:00:00Z", v: Some(1.0)),
        Tick(at: "2026-03-08T05:00:00Z", v: Some(2.0)),
        Tick(at: "2026-03-08T06:00:00Z", v: Some(3.0)),
        Tick(at: "2026-03-09T04:00:00Z", v: Some(4.0)),
        Tick(at: "2026-03-09T05:00:00Z", v: Some(5.0)),
    ])

fn reversed() -> Table[Tick]:
    std.table.from_rows([
        Tick(at: "2026-03-09T05:00:00Z", v: Some(5.0)),
        Tick(at: "2026-03-08T04:00:00Z", v: Some(1.0)),
    ])

fn roll(t: Table[Tick]) -> List[Float?]:
    t.rolling("total", 2, ws => ws.map(r => r.v.unwrap()).sum()).total

fn roll_by(t: Table[Tick]) -> List[Float?]:
    t.rolling_by("total", "at", std.time.duration(172800.0), ws => ws.map(r => r.v.unwrap()).sum()).total

fn resample_utc(t: Table[Tick]) -> Table[{ at: Timestamp, total: Float }]:
    t.resample("at", "1d", "total", ws => ws.map(r => r.v.unwrap()).sum())

fn resample_ny(t: Table[Tick]) -> Table[{ at: Timestamp, total: Float }]:
    t.resample_in_zone("at", "1d", "total", "America/New_York", ws => ws.map(r => r.v.unwrap()).sum())

fn unsorted(t: Table[Tick]) -> Table[{ at: Timestamp, total: Float }]:
    t.resample("at", "1d", "total", ws => ws.map(r => r.v.unwrap()).sum())

fn shifted(t: Table[Tick]) -> List[Float?]:
    t.shift("v", 1).v

fn diffed(t: Table[Tick]) -> List[Float?]:
    t.diff("v", 1).v

fn cumulative(t: Table[Tick]) -> List[Float?]:
    t.cum_sum("v").v

fn ranked(t: Table[Tick]) -> List[Float?]:
    t.rank("v").v
"#;

#[test]
fn rolling_window_matches_pandas() {
    let i = load(SRC);
    let t = i.call("ticks", vec![]).unwrap();
    // pandas: s.rolling(2).sum() -> [NaN, 3, 5, 7, 9]
    assert_eq!(
        floats(&i, "roll", &t),
        vec![None, Some(3.0), Some(5.0), Some(7.0), Some(9.0)]
    );
}

#[test]
fn rolling_by_duration_matches_pandas_two_day_window() {
    let i = load(SRC);
    let t = i.call("ticks", vec![]).unwrap();
    // pandas: s.rolling("2D").sum() -> [1, 3, 6, 10, 15]
    assert_eq!(
        floats(&i, "roll_by", &t),
        vec![Some(1.0), Some(3.0), Some(6.0), Some(10.0), Some(15.0)]
    );
}

#[test]
fn resample_uses_utc_days_without_a_zone() {
    let i = load(SRC);
    let t = i.call("ticks", vec![]).unwrap();
    let out = i.call("resample_utc", vec![t]).unwrap();
    let columns = match out {
        Value::Table(t) => t,
        other => panic!("expected a table, got {other:?}"),
    };
    let at = columns.batch.column(0).clone();
    assert_eq!(crate_time(&at, 0), "2026-03-08T00:00:00Z");
    assert_eq!(crate_time(&at, 1), "2026-03-09T00:00:00Z");
    // pandas: s.resample("1D").sum() -> [6, 9]
    let total = columns.batch.column(1).clone();
    assert_eq!(crate_f64(&total, 0), 6.0);
    assert_eq!(crate_f64(&total, 1), 9.0);
}

#[test]
fn resample_in_a_zone_follows_the_dst_change() {
    let i = load(SRC);
    let t = i.call("ticks", vec![]).unwrap();
    let out = i.call("resample_ny", vec![t]).unwrap();
    let columns = match out {
        Value::Table(t) => t,
        other => panic!("expected a table, got {other:?}"),
    };
    let at = columns.batch.column(0).clone();
    // 2026-03-08T04:00Z is 23:00 on 03-07 in New York, so pandas' tz-aware resample puts it in
    // the 03-07 bucket; in UTC it is a 03-08 row (see the test above).
    assert_eq!(crate_time(&at, 0), "2026-03-07T05:00:00Z");
    // Midnight on 03-08 is still EST (the clocks go forward at 02:00), hence 05:00Z.
    assert_eq!(crate_time(&at, 1), "2026-03-08T05:00:00Z");
    assert_eq!(crate_time(&at, 2), "2026-03-09T04:00:00Z");
    // pandas: s.tz_convert("America/New_York").resample("1D").sum() -> [1, 5, 9]
    let total = columns.batch.column(1).clone();
    assert_eq!(crate_f64(&total, 0), 1.0);
    assert_eq!(crate_f64(&total, 1), 5.0);
    assert_eq!(crate_f64(&total, 2), 9.0);
}

#[test]
fn time_operations_reject_a_table_that_is_not_sorted() {
    let i = load(SRC);
    let t = i.call("reversed", vec![]).unwrap();
    let e = i.call("unsorted", vec![t]).unwrap_err().to_string();
    assert!(e.contains("sorted by `at`"), "{e}");
    assert!(e.contains("sort_by"), "{e}");
}

#[test]
fn shift_diff_cum_sum_and_rank_match_pandas() {
    let i = load(SRC);
    let t = i.call("ticks", vec![]).unwrap();
    assert_eq!(
        floats(&i, "shifted", &t),
        vec![None, Some(1.0), Some(2.0), Some(3.0), Some(4.0)]
    );
    assert_eq!(
        floats(&i, "diffed", &t),
        vec![None, Some(1.0), Some(1.0), Some(1.0), Some(1.0)]
    );
    assert_eq!(
        floats(&i, "cumulative", &t),
        vec![Some(1.0), Some(3.0), Some(6.0), Some(10.0), Some(15.0)]
    );
    assert_eq!(
        floats(&i, "ranked", &t),
        vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)]
    );
}

fn crate_time(array: &std::sync::Arc<dyn arrow::array::Array>, i: usize) -> String {
    use arrow::array::TimestampMicrosecondArray;
    use arrow::temporal_conversions::as_datetime;
    let a = array
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .expect("timestamp column");
    chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(
        as_datetime::<arrow::datatypes::TimestampMicrosecondType>(a.value(i)).unwrap(),
        chrono::Utc,
    )
    .to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true)
}

fn crate_f64(array: &std::sync::Arc<dyn arrow::array::Array>, i: usize) -> f64 {
    use arrow::array::Float64Array;
    array
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("float column")
        .value(i)
}
