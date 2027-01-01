//! Differential tests for the RFC 0047 Arrow-native feature pipeline lowering (issue #631).
//!
//! Compares the lowered columnar plan against the DataFusion SQL path on generated Arrow batches
//! with duplicate keys, null `device_id`, null `country_code` and out-of-order `row_idx`, and
//! checks exact expected values for a hand-computed batch.

use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::record_batch::RecordBatch;
use telvax_runtime::{Interp, Value};

const QUERY_FAST: &str = "WITH cleaned AS (SELECT * FROM t WHERE amount IS NOT NULL AND amount > 0 AND country_code IS NOT NULL), ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY row_idx) AS rn FROM cleaned), dedup AS (SELECT * FROM ranked WHERE rn = 1), stats AS (SELECT AVG(amount) AS mean_amount, STDDEV_POP(amount) AS std_amount FROM dedup), cust AS (SELECT customer_id, COUNT(*)::DOUBLE AS customer_count, AVG(amount) AS customer_amount_mean FROM dedup GROUP BY customer_id), merch AS (SELECT merchant_id, COUNT(*)::DOUBLE AS merchant_count FROM dedup GROUP BY merchant_id) SELECT LN(d.amount + 1.0) AS log_amount, CAST(FLOOR(d.transaction_timestamp / 3600.0) AS BIGINT) % 24 AS hour, CASE WHEN d.country_code IN ('NG','RU') THEN 1.0 ELSE 0.0 END AS is_risk_country, CASE WHEN d.payment_method = 'crypto' THEN 1.0 ELSE 0.0 END AS is_crypto, CASE WHEN d.device_id IS NOT NULL AND d.device_id > 300000 THEN 1.0 ELSE 0.0 END AS is_new_device, c.customer_count, c.customer_amount_mean, m.merchant_count, (d.amount - s.mean_amount) / s.std_amount AS amount_z, d.is_fraud FROM dedup d CROSS JOIN stats s LEFT JOIN cust c ON d.customer_id = c.customer_id LEFT JOIN merch m ON d.merchant_id = m.merchant_id ORDER BY d.row_idx";

// Same plan, with CTE names that make `std.table.sql` fall back to DataFusion.
fn query_fallback() -> String {
    let re = regex::Regex::new(r"\b(cleaned|ranked|dedup|stats|cust|merch)\b").unwrap();
    re.replace_all(QUERY_FAST, |c: &regex::Captures| format!("{}_df", &c[1]))
        .into_owned()
}

const SRC: &str = r#"
type TxRow:
    row_idx: Int
    transaction_id: Int
    customer_id: Int
    merchant_id: Int
    amount: Float?
    transaction_timestamp: Int
    country_code: Text?
    payment_method: Text
    device_id: Int?
    is_fraud: Bool

type FeatureRow:
    log_amount: Float
    hour: Float
    is_risk_country: Float
    is_crypto: Float
    is_new_device: Float
    customer_count: Float
    customer_amount_mean: Float
    merchant_count: Float
    amount_z: Float
    is_fraud: Bool

fn features(t: Table[TxRow], query: Text) -> Table[FeatureRow]:
    std.table.sql(t, query)
"#;

fn load() -> Interp {
    let (ast, perrs) = telvax_parser::parse(SRC);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.is_empty(), "check: {diags:?}");
    Interp::new(hir).expect("globals should initialise")
}

#[allow(clippy::type_complexity)]
fn batch(
    rows: Vec<(
        i64,
        i64,
        i64,
        i64,
        Option<f64>,
        i64,
        Option<&str>,
        &str,
        Option<i64>,
        bool,
    )>,
) -> RecordBatch {
    let n = rows.len();
    let col_i64 =
        |f: fn(
            &(
                i64,
                i64,
                i64,
                i64,
                Option<f64>,
                i64,
                Option<&str>,
                &str,
                Option<i64>,
                bool,
            ),
        ) -> i64|
         -> ArrayRef { Arc::new(Int64Array::from(rows.iter().map(f).collect::<Vec<_>>())) };
    let amount: ArrayRef = Arc::new(Float64Array::from(
        rows.iter().map(|r| r.4).collect::<Vec<_>>(),
    ));
    let ts: ArrayRef = Arc::new(Int64Array::from(
        rows.iter().map(|r| r.5).collect::<Vec<_>>(),
    ));
    let country: ArrayRef = Arc::new(StringArray::from(
        rows.iter().map(|r| r.6).collect::<Vec<_>>(),
    ));
    let payment: ArrayRef = Arc::new(StringArray::from(
        rows.iter().map(|r| r.7).collect::<Vec<_>>(),
    ));
    let device: ArrayRef = Arc::new(Int64Array::from(
        rows.iter().map(|r| r.8).collect::<Vec<_>>(),
    ));
    let fraud: ArrayRef = Arc::new(BooleanArray::from(
        rows.iter().map(|r| r.9).collect::<Vec<_>>(),
    ));
    let schema = Arc::new(arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("row_idx", arrow::datatypes::DataType::Int64, false),
        arrow::datatypes::Field::new("transaction_id", arrow::datatypes::DataType::Int64, false),
        arrow::datatypes::Field::new("customer_id", arrow::datatypes::DataType::Int64, false),
        arrow::datatypes::Field::new("merchant_id", arrow::datatypes::DataType::Int64, false),
        arrow::datatypes::Field::new("amount", arrow::datatypes::DataType::Float64, true),
        arrow::datatypes::Field::new(
            "transaction_timestamp",
            arrow::datatypes::DataType::Int64,
            false,
        ),
        arrow::datatypes::Field::new("country_code", arrow::datatypes::DataType::Utf8, true),
        arrow::datatypes::Field::new("payment_method", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("device_id", arrow::datatypes::DataType::Int64, true),
        arrow::datatypes::Field::new("is_fraud", arrow::datatypes::DataType::Boolean, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            col_i64(|r| r.0),
            col_i64(|r| r.1),
            col_i64(|r| r.2),
            col_i64(|r| r.3),
            amount,
            ts,
            country,
            payment,
            device,
            fraud,
        ],
    )
    .unwrap()
    .slice(0, n)
}

fn feature_matrix(v: &Value) -> Vec<Vec<f64>> {
    let Value::Table(t) = v else {
        panic!("expected a Table")
    };
    (0..t.rows())
        .map(|i| {
            let Value::Struct(s) = t.row(i).unwrap() else {
                unreachable!()
            };
            s.fields
                .iter()
                .map(|(name, val)| match (name.as_str(), val) {
                    ("is_fraud", Value::Bool(b)) => {
                        if *b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (_, Value::Float(x)) => *x,
                    other => panic!("unexpected cell {other:?}"),
                })
                .collect()
        })
        .collect()
}

fn generated() -> RecordBatch {
    batch(vec![
        // row_idx, tx_id, cust, merch, amount, ts, country, payment, device, fraud
        (
            0,
            100,
            1,
            10,
            Some(10.0),
            3600 * 3 + 10,
            Some("NG"),
            "crypto",
            Some(300001),
            true,
        ),
        (
            1,
            100,
            1,
            10,
            Some(999.0),
            3600 * 4,
            Some("US"),
            "card",
            Some(100),
            false,
        ), // duplicate tx
        (
            2,
            101,
            1,
            11,
            None,
            3600 * 5,
            Some("US"),
            "card",
            None,
            false,
        ), // null amount
        (
            3,
            102,
            1,
            11,
            Some(-5.0),
            3600 * 6,
            Some("US"),
            "card",
            None,
            false,
        ), // amount <= 0
        (
            4,
            103,
            1,
            11,
            Some(20.0),
            3600 * 7,
            None,
            "card",
            None,
            false,
        ), // null country
        (
            5,
            104,
            2,
            10,
            Some(30.0),
            3600 * 8,
            Some("RU"),
            "card",
            None,
            false,
        ),
        (
            6,
            105,
            2,
            12,
            Some(40.0),
            3600 * 9 + 1,
            Some("US"),
            "crypto",
            Some(300000),
            true,
        ),
        (
            7,
            106,
            3,
            12,
            Some(5.0),
            3600 * 10,
            Some("GB"),
            "card",
            Some(400000),
            false,
        ),
    ])
}

#[test]
fn lowered_pipeline_matches_datafusion_and_exact_values() {
    let i = load();
    let t = Value::Table(Arc::new(telvax_runtime::TableVal::new(
        "TxRow".into(),
        generated(),
    )));
    let fast = feature_matrix(
        &i.call("features", vec![t.clone(), Value::str(QUERY_FAST)])
            .unwrap(),
    );
    let slow = feature_matrix(
        &i.call("features", vec![t, Value::str(query_fallback())])
            .unwrap(),
    );
    // Clean rows: 0, 1(dup of tx 100), 5, 6, 7 -> 4 unique rows in physical order.
    assert_eq!(fast.len(), 4);
    assert_eq!(fast.len(), slow.len());
    for (r, (a, b)) in fast.iter().zip(&slow).enumerate() {
        for (j, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 1e-9, "row {r} feature {j}: {x} vs {y}");
        }
    }
    let amounts = [10.0, 30.0, 40.0, 5.0];
    let mean = amounts.iter().sum::<f64>() / 4.0;
    let std = (amounts.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / 4.0).sqrt();
    let expected = vec![
        vec![
            11.0_f64.ln(),
            3.0,
            1.0,
            1.0,
            1.0,
            1.0,
            10.0,
            2.0,
            (10.0 - mean) / std,
            1.0,
        ],
        vec![
            31.0_f64.ln(),
            8.0,
            1.0,
            0.0,
            0.0,
            2.0,
            35.0,
            2.0,
            (30.0 - mean) / std,
            0.0,
        ],
        vec![
            41.0_f64.ln(),
            9.0,
            0.0,
            1.0,
            0.0,
            2.0,
            35.0,
            2.0,
            (40.0 - mean) / std,
            1.0,
        ],
        vec![
            6.0_f64.ln(),
            10.0,
            0.0,
            0.0,
            1.0,
            1.0,
            5.0,
            2.0,
            (5.0 - mean) / std,
            0.0,
        ],
    ];
    for (r, (a, e)) in fast.iter().zip(&expected).enumerate() {
        for (j, (x, y)) in a.iter().zip(e).enumerate() {
            assert!((x - y).abs() < 1e-9, "row {r} feature {j}: {x} vs {y}");
        }
    }
}
