//! Differential tests for the compact numeric list storage and compiled vectorized kernels
//! (RFC 0047 §4). Results must match the ordinary boxed interpreter path exactly.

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

fn run(src: &str, f: &str, args: Vec<Value>) -> Value {
    load(src)
        .call(f, args)
        .unwrap_or_else(|e| panic!("runtime error: {e}"))
}

fn pairwise_sum(xs: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    if xs.len() <= BLOCK {
        return xs.iter().copied().sum();
    }
    let mut totals: Vec<f64> = xs.chunks(BLOCK).map(|c| c.iter().copied().sum()).collect();
    while totals.len() > 1 {
        let mut next = Vec::with_capacity(totals.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < totals.len() {
            next.push(totals[i] + totals[i + 1]);
            i += 2;
        }
        if i < totals.len() {
            next.push(totals[i]);
        }
        totals = next;
    }
    totals[0]
}

fn round9(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let scale = 1e9;
    let scaled = x * scale;
    if !scaled.is_finite() {
        return x;
    }
    let rounded = scaled.round_ties_even() / scale;
    if rounded == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        rounded
    }
}

fn float_of(v: Value) -> f64 {
    match v {
        Value::Float(x) => x,
        other => panic!("expected Float, got {other:?}"),
    }
}

fn floats(v: Value) -> Vec<f64> {
    match v {
        Value::Vec(items) => items
            .snapshot()
            .into_iter()
            .map(|x| match x {
                Value::Float(x) => x,
                other => panic!("expected Float, got {other:?}"),
            })
            .collect(),
        other => panic!("expected a list, got {other:?}"),
    }
}

#[test]
fn map_range_to_rows_and_flatten_matches_boxed_values() {
    let src = r#"
fn build(n: Int) -> List[Float]:
    let rows = std.iter.map(range(0, n), i => [float(i), float(i) * 2.0 + 0.5])
    return std.iter.flat_map(rows, row => row)
"#;
    let got = floats(run(src, "build", vec![Value::Int(100)]));
    assert_eq!(got.len(), 200);
    for i in 0..100 {
        assert_eq!(got[2 * i], i as f64);
        assert_eq!(got[2 * i + 1], i as f64 * 2.0 + 0.5);
    }
}

#[test]
fn sum_and_round_to_have_identical_bits() {
    let src = r#"
fn total(n: Int) -> Float:
    return std.iter.sum(std.iter.map(range(0, n), i => float(i) / 7.0))

fn rounded(n: Int) -> List[Float]:
    let vals = std.iter.map(range(0, n), i => float(i) / 7.0)
    return std.iter.map(vals, x => std.math.round_to(x, 9))
"#;
    let xs: Vec<f64> = (0..1000).map(|i| i as f64 / 7.0).collect();
    let expected = pairwise_sum(&xs);
    assert_eq!(
        float_of(run(src, "total", vec![Value::Int(1000)])),
        expected
    );
    let got = floats(run(src, "rounded", vec![Value::Int(1000)]));
    for (i, g) in got.iter().enumerate() {
        assert_eq!(*g, round9(xs[i]));
    }
}

#[test]
fn row_matrix_column_and_standardization() {
    let src = r#"
fn scale(n: Int) -> List[Float]:
    let rows = std.iter.map(range(0, n), i => [float(i), float(i * 2)])
    let mu = [1.0, 2.0]
    let sd = [2.0, 4.0]
    let scaled = std.iter.map(rows, row => std.iter.map(std.iter.enumerate(row), e => (e.1 - mu[e.0]) / sd[e.0]))
    return std.iter.flat_map(scaled, row => row)
"#;
    let got = floats(run(src, "scale", vec![Value::Int(4)]));
    assert_eq!(got.len(), 8);
    for i in 0..4 {
        assert_eq!(got[2 * i], (i as f64 - 1.0) / 2.0);
        assert_eq!(got[2 * i + 1], (2.0 * i as f64 - 2.0) / 4.0);
    }

    let src2 = r#"
fn col(n: Int) -> List[Float]:
    let rows = std.iter.map(range(0, n), i => [float(i), float(i * 2)])
    return std.iter.map(rows, row => row[1])
"#;
    let got2 = floats(run(src2, "col", vec![Value::Int(4)]));
    assert_eq!(got2, vec![0.0, 2.0, 4.0, 6.0]);
}

#[test]
fn to_rows_view_reads_exact_columns() {
    let src = r#"
type R:
    a: Float
    b: Int
    c: Bool

fn read() -> Float:
    let t: Table[R] = std.table.from_rows([R(a: 1.25, b: 7, c: True), R(a: -3.5, b: 8, c: False)])
    let rows = std.table.to_rows(t)
    let picked = std.iter.map(range(0, std.iter.len(rows)), i => rows[i].a * float(rows[i].b))
    return std.iter.sum(picked)
"#;
    assert_eq!(float_of(run(src, "read", vec![])), 1.25 * 7.0 - 3.5 * 8.0);
}

#[test]
fn unsupported_closures_fall_back_without_losing_semantics() {
    let src = r#"
fn concatenate(n: Int) -> List[Text]:
    let tag = "x"
    return std.iter.map(range(0, n), i => tag + str(i))
"#;
    let v = run(src, "concatenate", vec![Value::Int(3)]);
    let items = match v {
        Value::Vec(v) => v.snapshot(),
        other => panic!("expected list, got {other:?}"),
    };
    assert_eq!(items.len(), 3);
    assert_eq!(format!("{}", items[0]), "x0");
    assert_eq!(format!("{}", items[2]), "x2");
}

#[test]
fn indicator_functions_and_int_maps_use_compact_storage() {
    let src = r#"
type R:
    flag: Bool
    a: Float

fn to_int(b: Bool) -> Int:
    if b:
        return 1
    return 0

fn run() -> Float:
    let t: Table[R] = std.table.from_rows([R(flag: True, a: 1.0), R(flag: False, a: 2.0), R(flag: True, a: 3.0)])
    let rows = std.table.to_rows(t)
    let ys = std.iter.map(range(0, 3), i => to_int(rows[i].flag))
    let fs = std.iter.map(ys, y => float(y))
    return std.iter.sum(fs)
"#;
    assert_eq!(float_of(run(src, "run", vec![])), 2.0);
}

#[test]
fn fused_checksum_chain_matches_manual_sha256_over_numpy_rounding() {
    use sha2::{Digest, Sha256};

    let src = r#"
type Row:
    a: Float
    b: Float

fn checksum(values: List[Float]) -> Text:
    let rounded = std.iter.map(values, x => std.math.round_to(x, 9))
    return std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(rounded)))

fn checksum_of_rows() -> Text:
    let t: Table[Row] = std.table.from_rows([
        Row(a: 1.2345678905, b: -0.0),
        Row(a: 0.0000000005, b: -0.0000000005),
        Row(a: 100000000000.0, b: -1.2345678905),
    ])
    let rows = std.table.to_rows(t)
    let flat = std.iter.flat_map(
        std.iter.map(range(0, 3), i => [rows[i].a, rows[i].b]),
        r => r,
    )
    return checksum(flat)
"#;
    let got = match run(src, "checksum_of_rows", vec![]) {
        Value::Str(s) => s.to_string(),
        other => panic!("expected Text, got {other:?}"),
    };
    let values = [
        1.2345678905f64,
        -0.0,
        0.0000000005,
        -0.0000000005,
        100000000000.0,
        -1.2345678905,
    ];
    let mut bytes = Vec::new();
    for x in values {
        bytes.extend_from_slice(&round9(x).to_le_bytes());
    }
    let want: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn fused_tensor_from_vec_flat_map_preserves_values_and_shape() {
    let src = r#"
type Row:
    a: Float
    b: Float
    c: Float

fn flattened_tensor() -> List[Float]:
    let t: Table[Row] = std.table.from_rows([
        Row(a: 1.0, b: 2.0, c: 3.0),
        Row(a: 4.0, b: 5.0, c: 6.0),
    ])
    let rows = std.table.to_rows(t)
    let flat = std.iter.flat_map(
        std.iter.map(range(0, 2), i => [rows[i].a, rows[i].b, rows[i].c]),
        r => r,
    )
    let t2: Tensor[f64, N, 3] = std.tensor.from_vec(flat)
    return std.tensor.to_vec(t2)
"#;
    let v = run(src, "flattened_tensor", vec![]);
    let got: Vec<f64> = match v {
        Value::Vec(items) => items
            .snapshot()
            .iter()
            .map(|x| match x {
                Value::Float(f) => *f,
                other => panic!("expected Float, got {other:?}"),
            })
            .collect(),
        other => panic!("expected List, got {other:?}"),
    };
    assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}
