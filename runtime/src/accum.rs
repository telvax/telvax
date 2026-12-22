//! Deterministic f64 accumulation contract (RFC 0050, #635).
//!
//! Split a reduction into contiguous blocks of 128 values, sum each block left-to-right in
//! ascending index order, then pairwise-combine the block totals (halving left-to-right, odd
//! tail last). Nothing here depends on the CPU, thread count, BLAS library or compiler
//! reassociation: no FMA contraction and no fast-math are used.

pub(crate) const BLOCK: usize = 128;

pub(crate) fn combine(mut totals: Vec<f64>) -> f64 {
    debug_assert!(!totals.is_empty());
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

/// Sum `xs` under the pairwise contract.
pub(crate) fn pairwise_sum(xs: &[f64]) -> f64 {
    if xs.len() <= BLOCK {
        let mut total = 0.0;
        for x in xs {
            total += x;
        }
        return total;
    }
    let mut totals = Vec::with_capacity(xs.len().div_ceil(BLOCK));
    for chunk in xs.chunks(BLOCK) {
        let mut total = 0.0;
        for x in chunk {
            total += x;
        }
        totals.push(total);
    }
    combine(totals)
}

/// Sum `f(0), .., f(n - 1)` under the pairwise contract without materializing the values.
pub(crate) fn pairwise_sum_by(n: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
    if n <= BLOCK {
        let mut total = 0.0;
        for i in 0..n {
            total += f(i);
        }
        return total;
    }
    let mut totals = Vec::with_capacity(n.div_ceil(BLOCK));
    for base in (0..n).step_by(BLOCK) {
        let end = (base + BLOCK).min(n);
        let mut total = 0.0;
        for i in base..end {
            total += f(i);
        }
        totals.push(total);
    }
    combine(totals)
}

/// Sum `a[i] * b[i]` for `i` in ascending order under the pairwise contract.
pub(crate) fn pairwise_dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    pairwise_sum_by(a.len(), |i| a[i] * b[i])
}

/// Sum products over the reduction dimension of a `matmul` output element.
///
/// `a` is indexed at `base_a + p * stride_a` and `b` at `base_b + p * stride_b` for
/// `p = 0..k`, i.e. ascending index order of the reduction dimension.
pub(crate) fn pairwise_dot_strided(
    a: &[f64],
    base_a: usize,
    stride_a: usize,
    b: &[f64],
    base_b: usize,
    stride_b: usize,
    k: usize,
) -> f64 {
    pairwise_sum_by(k, |p| a[base_a + p * stride_a] * b[base_b + p * stride_b])
}

/// Stable logistic sigmoid: `z >= 0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z))`.
pub(crate) fn stable_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_heavy_vector_is_deterministic() {
        let mut xs = vec![1.0e16, 1.0, -1.0, -1.0e16];
        xs.extend(std::iter::repeat_n(1.0e-8, 300));
        xs.push(-3.0e-6);
        assert_eq!(pairwise_sum(&xs), pairwise_sum(&xs));
        assert_eq!(pairwise_sum(&xs), pairwise_sum_by(xs.len(), |i| xs[i]));
    }

    #[test]
    fn block_boundary_matches_explicit_blocks() {
        let xs: Vec<f64> = (0..257).map(|i| (i as f64) * 0.1 - 12.8).collect();
        let blocks: Vec<f64> = xs
            .chunks(BLOCK)
            .map(|c| c.iter().copied().fold(0.0, |a, b| a + b))
            .collect();
        assert_eq!(pairwise_sum(&xs), combine(blocks));
    }

    #[test]
    fn strided_dot_matches_pairwise_dot() {
        let a: Vec<f64> = (0..300).map(|i| (i as f64) * 0.01).collect();
        let b: Vec<f64> = (0..300).map(|i| 1.0 - (i as f64) * 0.003).collect();
        assert_eq!(
            pairwise_dot(&a, &b),
            pairwise_dot_strided(&a, 0, 1, &b, 0, 1, 300)
        );
    }
}
