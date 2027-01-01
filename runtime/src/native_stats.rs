//! Deterministic column statistics and standardization over compact `f64` buffers (RFC 0055 §1).
//!
//! Column means and population standard deviations use the pairwise-128 accumulation contract of
//! RFC 0050 (`runtime/src/accum.rs`), identical to materialising each column with `std.iter.map`
//! and reducing it with `std.iter.sum`. Zero-variance columns use `sd = 1.0`.

use crate::accum::pairwise_sum_by;

/// Returns `(mu, sd)` for the `n` rows by `d` columns row-major buffer `data`.
pub(crate) fn column_stats(
    data: &[f64],
    n: usize,
    d: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if d == 0 || data.len() != n * d {
        return Err(format!(
            "std.tensor.standardize: expected {n} rows by {d} columns, found {} value(s)",
            data.len()
        ));
    }
    if n == 0 {
        return Err("std.tensor.standardize: cannot compute statistics over 0 rows".to_string());
    }
    let mut mu = Vec::with_capacity(d);
    let mut sd = Vec::with_capacity(d);
    for j in 0..d {
        let m = pairwise_sum_by(n, |i| data[i * d + j]) / n as f64;
        let v = pairwise_sum_by(n, |i| {
            let z = data[i * d + j] - m;
            z * z
        }) / n as f64;
        let s = v.sqrt();
        let s = if s == 0.0 { 1.0 } else { s };
        if !m.is_finite() || !s.is_finite() {
            return Err(format!(
                "std.tensor.standardize: non-finite statistics in column {j} (mu = {m}, sd = {s})"
            ));
        }
        mu.push(m);
        sd.push(s);
    }
    Ok((mu, sd))
}

/// Applies precomputed `(mu, sd)` to the `n` by `d` row-major buffer `data`.
pub(crate) fn apply_stats(
    data: &[f64],
    n: usize,
    d: usize,
    mu: &[f64],
    sd: &[f64],
) -> Result<Vec<f64>, String> {
    if mu.len() != d || sd.len() != d {
        return Err(format!(
            "std.tensor.standardize: statistics have {} mean(s) and {} deviation(s), expected {d}",
            mu.len(),
            sd.len()
        ));
    }
    for (j, (m, s)) in mu.iter().zip(sd).enumerate() {
        if !m.is_finite() || !s.is_finite() {
            return Err(format!(
                "std.tensor.standardize: non-finite statistics in column {j} (mu = {m}, sd = {s})"
            ));
        }
        if *s == 0.0 {
            return Err(format!(
                "std.tensor.standardize: zero standard deviation in column {j}"
            ));
        }
    }
    if data.len() != n * d {
        return Err(format!(
            "std.tensor.standardize: expected {n} rows by {d} columns, found {} value(s)",
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(data.len());
    for i in 0..n {
        let base = i * d;
        for j in 0..d {
            out.push((data[base + j] - mu[j]) / sd[j]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_stats_match_pairwise_contract() {
        let d = 2;
        let n = 300;
        let data: Vec<f64> = (0..n)
            .flat_map(|i| [i as f64 * 0.1, (i % 7) as f64 - 3.0])
            .collect();
        let (mu, sd) = column_stats(&data, n, d).unwrap();
        for j in 0..d {
            let col: Vec<f64> = (0..n).map(|i| data[i * d + j]).collect();
            let m = crate::accum::pairwise_sum(&col) / n as f64;
            let v = crate::accum::pairwise_sum_by(n, |i| (col[i] - m) * (col[i] - m)) / n as f64;
            assert_eq!(mu[j], m);
            assert_eq!(sd[j], (if v.sqrt() == 0.0 { 1.0 } else { v.sqrt() }));
        }
    }

    #[test]
    fn zero_variance_columns_use_unit_deviation() {
        let data = vec![3.0, 1.0, 3.0, 5.0, 3.0, -2.0];
        let (mu, sd) = column_stats(&data, 3, 2).unwrap();
        assert_eq!(mu, vec![3.0, 1.3333333333333333]);
        assert_eq!(sd[0], 1.0);
        let out = apply_stats(&data, 3, 2, &mu, &sd).unwrap();
        assert_eq!(out[0], 0.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[4], 0.0);
    }
}
