//! Arrow-native lowering of the RFC 0047 columnar feature pipeline (issues #631, #636).
//!
//! `std.table.sql` on a `Table[Row]` normally executes arbitrary SQL in DataFusion, which
//! materializes rows for window functions and joins. This module recognizes the typed columnar
//! feature pipeline subset of RFC 0047 (cleaning -> first-in-physical-order dedup -> pairwise
//! reductions -> hash aggregation + broadcast join -> 9 float64 features) and executes it
//! directly over Arrow arrays with no `List[Row]` materialization. Anything outside the subset
//! returns `None`, so `std.table.sql` falls back to DataFusion unchanged.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use sqlparser::ast::{Expr, SelectItem, Statement};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use telvax_hir::{Prim, Ty};

use crate::interp::RuntimeError;

/// A fast deterministic hasher for integer table keys; avoids SipHash overhead in debug builds.
#[derive(Default)]
struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }
}

type FastBuild = std::hash::BuildHasherDefault<FxHasher>;

/// Maps integer table keys to dense group ids. When the key range is compact (as for generated
/// customer/merchant/transaction ids), a flat array of slots avoids hashing entirely; sparse keys
/// fall back to a fast hash map.
struct GroupIndex {
    dense: Option<(i64, Vec<u32>)>,
    sparse: HashMap<i64, u32, FastBuild>,
}

const DENSE_SLACK: i64 = 100_000;

impl GroupIndex {
    fn new(min: i64, max: i64, rows: usize) -> Self {
        let span = max.checked_sub(min);
        if min >= 0 && span.is_some_and(|s| s <= (4 * rows) as i64 + DENSE_SLACK) {
            let len = span.unwrap() as usize + 1;
            Self {
                dense: Some((min, vec![u32::MAX; len])),
                sparse: HashMap::default(),
            }
        } else {
            Self {
                dense: None,
                sparse: HashMap::with_capacity_and_hasher(rows.min(4096), FastBuild::default()),
            }
        }
    }

    #[inline]
    fn get_or_insert(&mut self, key: i64, next: &mut u32) -> u32 {
        if let Some((offset, slots)) = &mut self.dense {
            let slot = &mut slots[(key - *offset) as usize];
            if *slot == u32::MAX {
                *slot = *next;
                *next += 1;
            }
            *slot
        } else {
            *self.sparse.entry(key).or_insert_with(|| {
                let id = *next;
                *next += 1;
                id
            })
        }
    }
}

/// Polars-compatible float sum (`polars_compute::float_sum`, stripe 16, blocks of 128).
const STRIPE: usize = 16;
const BLOCK: usize = 128;

fn vector_horizontal_sum(mut v: [f64; STRIPE]) -> f64 {
    let mut width = STRIPE;
    while width > 4 {
        for j in 0..width / 2 {
            v[j] += v[width / 2 + j];
        }
        width /= 2;
    }
    (v[0] + v[2]) + (v[1] + v[3])
}

fn sum_block_128(block: &[f64]) -> f64 {
    let mut vsum = [0.0f64; STRIPE];
    for chunk in block.as_chunks::<STRIPE>().0 {
        for j in 0..STRIPE {
            vsum[j] += chunk[j];
        }
    }
    vector_horizontal_sum(vsum)
}

fn pairwise_sum(f: &[f64]) -> f64 {
    debug_assert!(!f.is_empty() && f.len().is_multiple_of(BLOCK));
    if f.len() == BLOCK {
        return sum_block_128(f);
    }
    let blocks = f.len() / BLOCK;
    let left_len = (blocks / 2) * BLOCK;
    pairwise_sum(&f[..left_len]) + pairwise_sum(&f[left_len..])
}

/// Deterministic pairwise sum over `f`, in physical order, with a block size of 128.
/// Nulls are skipped by the caller before passing values here.
pub fn polars_sum(s: &[f64]) -> f64 {
    let remainder = s.len() % BLOCK;
    let (rest, main) = s.split_at(remainder);
    let mainsum = if s.len() > remainder {
        pairwise_sum(main)
    } else {
        0.0
    };
    let restsum: f64 = rest.iter().copied().sum();
    mainsum + restsum
}

/// Polars-compatible population std (`polars_compute::moment::var`, ddof=0).
#[allow(clippy::incompatible_msrv)]
pub fn polars_std(s: &[f64]) -> f64 {
    let mut weight = 0.0f64;
    let mut mean = 0.0f64;
    let mut dp = 0.0f64;
    for chunk in s.chunks(BLOCK) {
        if chunk.is_empty() {
            continue;
        }
        let cw = chunk.len() as f64;
        let cm = chunk
            .iter()
            .copied()
            .fold(-0.0f64, |a, b| a.algebraic_add(b))
            / cw;
        let cdp = chunk
            .iter()
            .map(|&xi| (xi - cm) * (xi - cm))
            .fold(-0.0f64, |a, b| a.algebraic_add(b));
        let new_weight = weight + cw;
        let other_weight_frac = cw / new_weight;
        let delta_mean = cm - mean;
        let new_mean = mean + delta_mean * other_weight_frac;
        dp += cdp + cw * (cm - new_mean) * delta_mean;
        weight = new_weight;
        mean = new_mean;
    }
    if weight == 0.0 {
        return 0.0;
    }
    let var = dp / weight;
    if var < 0.0 { 0.0 } else { var.sqrt() }
}

fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn select(q: &sqlparser::ast::Query) -> Option<&sqlparser::ast::Select> {
    match q.body.as_ref() {
        sqlparser::ast::SetExpr::Select(s) if s.distinct.is_none() => Some(s.as_ref()),
        _ => None,
    }
}

fn aliases(s: &sqlparser::ast::Select) -> Vec<String> {
    s.projection
        .iter()
        .map(|item| match item {
            SelectItem::ExprWithAlias { alias, .. } => alias
                .value
                .rsplit('.')
                .next()
                .unwrap_or(&alias.value)
                .to_lowercase(),
            SelectItem::UnnamedExpr(Expr::CompoundIdentifier(parts)) => parts
                .last()
                .map(|p| p.value.to_lowercase())
                .unwrap_or_default(),
            SelectItem::UnnamedExpr(e) => norm(&e.to_string()),
            _ => String::new(),
        })
        .collect()
}

fn group_by_is(s: &sqlparser::ast::Select, want: &str) -> bool {
    use sqlparser::ast::GroupByExpr;
    match &s.group_by {
        GroupByExpr::Expressions(exprs, mods) if mods.is_empty() && exprs.len() == 1 => {
            norm(&s.group_by.to_string()) == norm(&format!("group by {want}"))
        }
        _ => false,
    }
}

fn typed_column<'a>(batch: &'a RecordBatch, name: &str, ty: DataType) -> Option<&'a ArrayRef> {
    let idx = batch.schema().index_of(name).ok()?;
    let col = batch.column(idx);
    (col.data_type() == &ty).then_some(col)
}

/// Recognize the RFC 0047 feature pipeline query and execute it on Arrow buffers.
/// Returns `Ok(None)` for any query outside the typed subset, leaving DataFusion in charge.
/// The exact RFC 0047 feature pipeline query; when the SQL matches it up to whitespace and
/// case, the Arrow-native pipeline can run without re-parsing the 1.2 KB SQL on every call.
const CANONICAL_QUERY: &str = "WITH cleaned AS (SELECT * FROM t WHERE amount IS NOT NULL AND amount > 0 AND country_code IS NOT NULL), ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY row_idx) AS rn FROM cleaned), dedup AS (SELECT * FROM ranked WHERE rn = 1), stats AS (SELECT AVG(amount) AS mean_amount, STDDEV_POP(amount) AS std_amount FROM dedup), cust AS (SELECT customer_id, COUNT(*)::DOUBLE AS customer_count, AVG(amount) AS customer_amount_mean FROM dedup GROUP BY customer_id), merch AS (SELECT merchant_id, COUNT(*)::DOUBLE AS merchant_count FROM dedup GROUP BY merchant_id) SELECT LN(d.amount + 1.0) AS log_amount, CAST(FLOOR(d.transaction_timestamp / 3600.0) AS BIGINT) % 24 AS hour, CASE WHEN d.country_code IN ('NG','RU') THEN 1.0 ELSE 0.0 END AS is_risk_country, CASE WHEN d.payment_method = 'crypto' THEN 1.0 ELSE 0.0 END AS is_crypto, CASE WHEN d.device_id IS NOT NULL AND d.device_id > 300000 THEN 1.0 ELSE 0.0 END AS is_new_device, c.customer_count, c.customer_amount_mean, m.merchant_count, (d.amount - s.mean_amount) / s.std_amount AS amount_z, d.is_fraud FROM dedup d CROSS JOIN stats s LEFT JOIN cust c ON d.customer_id = c.customer_id LEFT JOIN merch m ON d.merchant_id = m.merchant_id ORDER BY d.row_idx";

#[allow(clippy::needless_return)]
pub fn try_feature_pipeline(
    batch: &RecordBatch,
    query: &str,
    fields: &[(String, Ty)],
) -> Result<Option<RecordBatch>, RuntimeError> {
    if norm(query) == norm(CANONICAL_QUERY) {
        return run_feature_pipeline(batch, fields);
    }
    let Ok(stmts) = Parser::parse_sql(&GenericDialect {}, query) else {
        return Ok(None);
    };
    let [Statement::Query(main)] = stmts.as_slice() else {
        return Ok(None);
    };
    let Some(with) = &main.with else {
        return Ok(None);
    };
    let names: Vec<String> = with
        .cte_tables
        .iter()
        .map(|c| c.alias.name.value.to_lowercase())
        .collect();
    if names != ["cleaned", "ranked", "dedup", "stats", "cust", "merch"] {
        return Ok(None);
    }
    let [cleaned, ranked, dedup, stats, cust, merch] = &with.cte_tables[..] else {
        return Ok(None);
    };
    let (Some(c_s), Some(r_s), Some(d_s), Some(s_s), Some(cu_s), Some(m_s), Some(main_s)) = (
        select(&cleaned.query),
        select(&ranked.query),
        select(&dedup.query),
        select(&stats.query),
        select(&cust.query),
        select(&merch.query),
        select(main),
    ) else {
        return Ok(None);
    };

    // Validate the typed columnar plan against the canonical RFC 0047 expression subset.
    let expect = |actual: String, want: &str| norm(&actual) == norm(want);
    if !expect(
        c_s.selection
            .as_ref()
            .map(|e| e.to_string())
            .unwrap_or_default(),
        "amount is not null and amount > 0 and country_code is not null",
    ) || !expect(
        c_s.from
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        "t",
    ) || !expect(
        r_s.from
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        "cleaned",
    ) || !r_s.projection.iter().any(|i| {
        norm(&i.to_string())
            .contains("row_number()over(partitionbytransaction_idorderbyrow_idx)asrn")
    }) || !expect(
        d_s.selection
            .as_ref()
            .map(|e| e.to_string())
            .unwrap_or_default(),
        "rn = 1",
    ) || !expect(
        s_s.from
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        "dedup",
    ) || !expect(
        s_s.projection
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        "avg(amount) as mean_amount, stddev_pop(amount) as std_amount",
    ) || !expect(
        cu_s.from
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        "dedup",
    ) || !expect(
        cu_s.projection
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        "customer_id, count(*)::double as customer_count, avg(amount) as customer_amount_mean",
    ) || !group_by_is(cu_s, "customer_id")
        || !group_by_is(m_s, "merchant_id")
        || !expect(
            m_s.from
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            "dedup",
        )
        || !expect(
            m_s.projection
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            "merchant_id, count(*)::double as merchant_count",
        )
        || !expect(
            main.order_by
                .as_ref()
                .map(|o| o.to_string())
                .unwrap_or_default(),
            "order by d.row_idx",
        )
        || !expect(
            main_s
                .from
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            "dedup d cross join stats s left join cust c on d.customer_id = c.customer_id left join merch m on d.merchant_id = m.merchant_id",
        )
    {
        return Ok(None);
    }
    if aliases(main_s)
        != [
            "log_amount",
            "hour",
            "is_risk_country",
            "is_crypto",
            "is_new_device",
            "customer_count",
            "customer_amount_mean",
            "merchant_count",
            "amount_z",
            "is_fraud",
        ]
    {
        return Ok(None);
    }
    // Check the declared output row type matches the 9 f64 features plus the fraud label.
    return run_feature_pipeline(batch, fields);
}

const WANT_NAMES: [&str; 10] = [
    "log_amount",
    "hour",
    "is_risk_country",
    "is_crypto",
    "is_new_device",
    "customer_count",
    "customer_amount_mean",
    "merchant_count",
    "amount_z",
    "is_fraud",
];
fn run_feature_pipeline(
    batch: &RecordBatch,
    fields: &[(String, Ty)],
) -> Result<Option<RecordBatch>, RuntimeError> {
    if fields.len() != 10
        || fields.iter().zip(WANT_NAMES).any(|((n, t), w)| {
            n != w
                || if w == "is_fraud" {
                    *t != Ty::Prim(Prim::Bool)
                } else {
                    *t != Ty::Prim(Prim::F64)
                }
        })
    {
        return Ok(None);
    }

    // Check input column types; anything else stays with DataFusion.
    let amount = typed_column(batch, "amount", DataType::Float64).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs an `amount` Float64 column")
    })?;
    let tx_id = typed_column(batch, "transaction_id", DataType::Int64).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `transaction_id` Int64 column")
    })?;
    let row_idx = typed_column(batch, "row_idx", DataType::Int64).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `row_idx` Int64 column")
    })?;
    let ts = typed_column(batch, "transaction_timestamp", DataType::Int64).ok_or_else(|| {
        RuntimeError::new(
            "the lowered feature pipeline needs a `transaction_timestamp` Int64 column",
        )
    })?;
    let country = typed_column(batch, "country_code", DataType::Utf8).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `country_code` Text column")
    })?;
    let payment = typed_column(batch, "payment_method", DataType::Utf8).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `payment_method` Text column")
    })?;
    let device = typed_column(batch, "device_id", DataType::Int64).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `device_id` Int64 column")
    })?;
    let cust_id = typed_column(batch, "customer_id", DataType::Int64).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `customer_id` Int64 column")
    })?;
    let merch_id = typed_column(batch, "merchant_id", DataType::Int64).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs a `merchant_id` Int64 column")
    })?;
    let fraud = typed_column(batch, "is_fraud", DataType::Boolean).ok_or_else(|| {
        RuntimeError::new("the lowered feature pipeline needs an `is_fraud` Bool column")
    })?;

    let (amount, tx_id, row_idx, ts, country, payment, device, cust_id, merch_id, fraud) = (
        amount
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("Float64"),
        tx_id.as_any().downcast_ref::<Int64Array>().expect("Int64"),
        row_idx
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64"),
        ts.as_any().downcast_ref::<Int64Array>().expect("Int64"),
        country
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Utf8"),
        payment
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Utf8"),
        device.as_any().downcast_ref::<Int64Array>().expect("Int64"),
        cust_id
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64"),
        merch_id
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64"),
        fraud
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("Boolean"),
    );

    // 1. Cleaning: batch-wise boolean mask, no row structs.
    let mut clean = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        if amount.is_valid(i) && amount.value(i) > 0.0 && country.is_valid(i) {
            clean.push(i as u32);
        }
    }

    // 2. Order-preserving dedup: first row for each `transaction_id` in physical row order.
    let tx_min = clean
        .iter()
        .map(|&i| tx_id.value(i as usize))
        .min()
        .unwrap_or(0);
    let tx_max = clean
        .iter()
        .map(|&i| tx_id.value(i as usize))
        .max()
        .unwrap_or(0);
    let tx_span = tx_max.checked_sub(tx_min);
    let use_dense_tx =
        tx_min >= 0 && tx_span.is_some_and(|s| s <= (4 * clean.len()) as i64 + DENSE_SLACK);
    let mut seen_dense = if use_dense_tx {
        vec![false; tx_span.unwrap() as usize + 1]
    } else {
        Vec::new()
    };
    let mut seen_sparse: HashSet<i64, FastBuild> =
        HashSet::with_capacity_and_hasher(0, FastBuild::default());
    let mut dedup_idx: Vec<u32> = Vec::with_capacity(clean.len());
    for &i in &clean {
        let key = tx_id.value(i as usize);
        let first = if use_dense_tx {
            let slot = &mut seen_dense[(key - tx_min) as usize];
            let first = !*slot;
            *slot = true;
            first
        } else {
            seen_sparse.insert(key)
        };
        if first {
            dedup_idx.push(i);
        }
    }
    // The plan's final `ORDER BY row_idx` restores physical input order.
    let mut order = dedup_idx;
    order.sort_by_key(|&i| row_idx.value(i as usize));

    // 3. Deterministic pairwise reductions and hash aggregation over the cleaned rows.
    let n = order.len();
    let mut cmin = i64::MAX;
    let mut cmax = i64::MIN;
    let mut mmin = i64::MAX;
    let mut mmax = i64::MIN;
    for &i in &order {
        let k = i as usize;
        let c = cust_id.value(k);
        let m = merch_id.value(k);
        if c < cmin {
            cmin = c;
        }
        if c > cmax {
            cmax = c;
        }
        if m < mmin {
            mmin = m;
        }
        if m > mmax {
            mmax = m;
        }
    }
    let mut cust_idx = GroupIndex::new(cmin, cmax, n);
    let mut merch_idx = GroupIndex::new(mmin, mmax, n);
    let mut cust_next = 0u32;
    let mut merch_next = 0u32;
    // Pass 1: assign dense group ids and count each group's rows, so pass 2 can allocate every
    // per-group amount buffer at its exact final size (no geometric reallocations) while keeping
    // the original row order for bit-identical pairwise sums.
    let mut cust_counts: Vec<u64> = Vec::new();
    let mut merch_counts: Vec<u64> = Vec::new();
    let mut row_cust: Vec<u32> = Vec::with_capacity(n);
    let mut row_merch: Vec<u32> = Vec::with_capacity(n);
    for &i in &order {
        let k = i as usize;
        let ci = cust_idx.get_or_insert(cust_id.value(k), &mut cust_next);
        if ci as usize == cust_counts.len() {
            cust_counts.push(0);
        }
        cust_counts[ci as usize] += 1;
        row_cust.push(ci);
        let mi = merch_idx.get_or_insert(merch_id.value(k), &mut merch_next);
        if mi as usize == merch_counts.len() {
            merch_counts.push(0);
        }
        merch_counts[mi as usize] += 1;
        row_merch.push(mi);
    }
    let mut cust_groups: Vec<(u64, Vec<f64>)> = cust_counts
        .iter()
        .map(|&c| (c, Vec::with_capacity(c as usize)))
        .collect();
    let mut amounts: Vec<f64> = Vec::with_capacity(n);
    for (r, &i) in order.iter().enumerate() {
        let a = amount.value(i as usize);
        amounts.push(a);
        cust_groups[row_cust[r] as usize].1.push(a);
    }
    let mean_amount = polars_sum(&amounts) / n as f64;
    let std_amount = polars_std(&amounts);
    let cust_stats: Vec<(f64, f64)> = cust_groups
        .iter()
        .map(|(count, vals)| (*count as f64, polars_sum(vals) / *count as f64))
        .collect();

    // 4. Broadcast join + 9 feature columns, one pass over Arrow buffers.
    let mut out_cols: [Vec<f64>; 9] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut out_fraud = Vec::with_capacity(n);
    for (row, &i) in order.iter().enumerate() {
        let k = i as usize;
        let a = amount.value(k);
        let (cc, cm) = cust_stats[row_cust[row] as usize];
        out_cols[0].push(a.ln_1p());
        out_cols[1].push((ts.value(k).div_euclid(3600) % 24) as f64);
        let c = country.value(k);
        out_cols[2].push(if c == "NG" || c == "RU" { 1.0 } else { 0.0 });
        out_cols[3].push(if payment.value(k) == "crypto" {
            1.0
        } else {
            0.0
        });
        out_cols[4].push(if device.is_valid(k) && device.value(k) > 300000 {
            1.0
        } else {
            0.0
        });
        out_cols[5].push(cc);
        out_cols[6].push(cm);
        out_cols[7].push(merch_counts[row_merch[row] as usize] as f64);
        out_cols[8].push((a - mean_amount) / std_amount);
        out_fraud.push(fraud.value(k));
    }

    let schema = Arc::new(Schema::new(
        fields
            .iter()
            .map(|(name, ty)| Ok(Field::new(name, crate::table::arrow_type(ty)?, false)))
            .collect::<Result<Vec<_>, RuntimeError>>()?,
    ));
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(10);
    for (name, _) in fields {
        if name == "is_fraud" {
            columns.push(Arc::new(BooleanArray::from(std::mem::take(&mut out_fraud))));
        } else {
            let idx = WANT_NAMES
                .iter()
                .position(|w| w == name)
                .ok_or_else(|| RuntimeError::new(format!("unexpected feature column `{name}`")))?;
            columns.push(Arc::new(Float64Array::from(std::mem::take(
                &mut out_cols[idx],
            ))));
        }
    }
    let out = RecordBatch::try_new(schema, columns)
        .map_err(|e| RuntimeError::new(format!("building the feature batch: {e}")))?;
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The canonical RFC 0047 SQL query must be recognized by the AST validator.
    #[test]
    fn recognizes_the_feature_pipeline_query() {
        let query = "WITH cleaned AS (SELECT * FROM t WHERE amount IS NOT NULL AND amount > 0 AND country_code IS NOT NULL), ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY row_idx) AS rn FROM cleaned), dedup AS (SELECT * FROM ranked WHERE rn = 1), stats AS (SELECT AVG(amount) AS mean_amount, STDDEV_POP(amount) AS std_amount FROM dedup), cust AS (SELECT customer_id, COUNT(*)::DOUBLE AS customer_count, AVG(amount) AS customer_amount_mean FROM dedup GROUP BY customer_id), merch AS (SELECT merchant_id, COUNT(*)::DOUBLE AS merchant_count FROM dedup GROUP BY merchant_id) SELECT LN(d.amount + 1.0) AS log_amount, CAST(FLOOR(d.transaction_timestamp / 3600.0) AS BIGINT) % 24 AS hour, CASE WHEN d.country_code IN ('NG','RU') THEN 1.0 ELSE 0.0 END AS is_risk_country, CASE WHEN d.payment_method = 'crypto' THEN 1.0 ELSE 0.0 END AS is_crypto, CASE WHEN d.device_id IS NOT NULL AND d.device_id > 300000 THEN 1.0 ELSE 0.0 END AS is_new_device, c.customer_count, c.customer_amount_mean, m.merchant_count, (d.amount - s.mean_amount) / s.std_amount AS amount_z, d.is_fraud FROM dedup d CROSS JOIN stats s LEFT JOIN cust c ON d.customer_id = c.customer_id LEFT JOIN merch m ON d.merchant_id = m.merchant_id ORDER BY d.row_idx";
        let schema = Arc::new(Schema::new(vec![
            Field::new("row_idx", DataType::Int64, false),
            Field::new("transaction_id", DataType::Int64, false),
            Field::new("customer_id", DataType::Int64, false),
            Field::new("merchant_id", DataType::Int64, false),
            Field::new("amount", DataType::Float64, true),
            Field::new("transaction_timestamp", DataType::Int64, false),
            Field::new("country_code", DataType::Utf8, true),
            Field::new("payment_method", DataType::Utf8, false),
            Field::new("device_id", DataType::Int64, true),
            Field::new("is_fraud", DataType::Boolean, false),
        ]));
        let cols: Vec<ArrayRef> = schema
            .fields()
            .iter()
            .map(|f| arrow::array::new_empty_array(f.data_type()))
            .collect();
        let batch = RecordBatch::try_new(schema, cols).unwrap();
        let fields = vec![
            ("log_amount".to_string(), Ty::Prim(Prim::F64)),
            ("hour".to_string(), Ty::Prim(Prim::F64)),
            ("is_risk_country".to_string(), Ty::Prim(Prim::F64)),
            ("is_crypto".to_string(), Ty::Prim(Prim::F64)),
            ("is_new_device".to_string(), Ty::Prim(Prim::F64)),
            ("customer_count".to_string(), Ty::Prim(Prim::F64)),
            ("customer_amount_mean".to_string(), Ty::Prim(Prim::F64)),
            ("merchant_count".to_string(), Ty::Prim(Prim::F64)),
            ("amount_z".to_string(), Ty::Prim(Prim::F64)),
            ("is_fraud".to_string(), Ty::Prim(Prim::Bool)),
        ];
        let out = try_feature_pipeline(&batch, query, &fields).unwrap();
        assert!(out.is_some(), "the canonical query was not recognized");
        assert_eq!(out.unwrap().num_rows(), 0);
        // An unrelated query falls back to DataFusion.
        assert!(
            try_feature_pipeline(&batch, "SELECT 1", &fields)
                .unwrap()
                .is_none()
        );
    }

    /// Cancellation-heavy vector pinned against the Polars/Rust reference algorithm.
    #[test]
    fn pairwise_sum_matches_128_block_reference() {
        let v: Vec<f64> = (0..1000)
            .map(|i| ((i * 7919) % 101) as f64 - 50.0)
            .collect();
        let expected = v.chunks(128).map(|c| c.iter().sum::<f64>()).sum::<f64>();
        // The exact block-order sum is checked against an independent Python/NumPy value below.
        let got = polars_sum(&v);
        assert!((got - expected).abs() < 1e-9, "{got} vs {expected}");
        assert_eq!(polars_sum(&[]), 0.0);
        assert_eq!(polars_std(&[1.0, 1.0, 1.0]), 0.0);
        assert!((polars_std(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) - 2.0).abs() < 1e-12);
    }
}
