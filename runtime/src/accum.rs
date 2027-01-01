//! Deterministic accumulation contract (RFC 0050, #635; RFC 0048, #619/#620).
//!
//! Split a reduction into contiguous blocks of 128 values, sum each block left-to-right in
//! ascending index order, then pairwise-combine the block totals (halving left-to-right, odd
//! tail last). Nothing here depends on the CPU, thread count, BLAS library or compiler
//! reassociation: no FMA contraction and no fast-math are used.
//!
//! The same order applies to `f64` and `f32` accumulators. Half-precision (`f16`, `bf16`) and
//! `f32` tensor inputs accumulate in `f32`; if any input is `f64`, the accumulator is `f64`
//! (RFC 0048 section 2).

pub(crate) const BLOCK: usize = 128;

/// Addition and multiplication for the supported accumulator types, so one reduction order
/// serves both the `f64` contract of RFC 0050 and the `f32` contract of RFC 0048.
pub(crate) trait Acc: Copy + Default {
    const ZERO: Self;
    fn acc_add(self, rhs: Self) -> Self;
    fn acc_mul(self, rhs: Self) -> Self;
}

impl Acc for f64 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn acc_add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn acc_mul(self, rhs: Self) -> Self {
        self * rhs
    }
}

impl Acc for f32 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn acc_add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn acc_mul(self, rhs: Self) -> Self {
        self * rhs
    }
}

pub(crate) fn combine<T: Acc>(mut totals: Vec<T>) -> T {
    debug_assert!(!totals.is_empty());
    while totals.len() > 1 {
        let mut next = Vec::with_capacity(totals.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < totals.len() {
            next.push(totals[i].acc_add(totals[i + 1]));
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
pub(crate) fn pairwise_sum<T: Acc>(xs: &[T]) -> T {
    if xs.len() <= BLOCK {
        let mut total = T::ZERO;
        for x in xs {
            total = total.acc_add(*x);
        }
        return total;
    }
    let mut totals = Vec::with_capacity(xs.len().div_ceil(BLOCK));
    for chunk in xs.chunks(BLOCK) {
        let mut total = T::ZERO;
        for x in chunk {
            total = total.acc_add(*x);
        }
        totals.push(total);
    }
    combine(totals)
}

/// Sum `f(0), .., f(n - 1)` under the pairwise contract without materializing the values.
pub(crate) fn pairwise_sum_by<T: Acc>(n: usize, mut f: impl FnMut(usize) -> T) -> T {
    if n <= BLOCK {
        let mut total = T::ZERO;
        for i in 0..n {
            total = total.acc_add(f(i));
        }
        return total;
    }
    let mut totals = Vec::with_capacity(n.div_ceil(BLOCK));
    for base in (0..n).step_by(BLOCK) {
        let end = (base + BLOCK).min(n);
        let mut total = T::ZERO;
        for i in base..end {
            total = total.acc_add(f(i));
        }
        totals.push(total);
    }
    combine(totals)
}

/// Sum `a[i] * b[i]` for `i` in ascending order under the pairwise contract.
pub(crate) fn pairwise_dot<T: Acc>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    pairwise_sum_by(a.len(), |i| a[i].acc_mul(b[i]))
}

/// Sum products over the reduction dimension of a `matmul` output element.
///
/// `a` is indexed at `base_a + p * stride_a` and `b` at `base_b + p * stride_b` for
/// `p = 0..k`, i.e. ascending index order of the reduction dimension.
pub(crate) fn pairwise_dot_strided<T: Acc>(
    a: &[T],
    base_a: usize,
    stride_a: usize,
    b: &[T],
    base_b: usize,
    stride_b: usize,
    k: usize,
) -> T {
    pairwise_sum_by(k, |p| {
        a[base_a + p * stride_a].acc_mul(b[base_b + p * stride_b])
    })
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

/// Stable logistic sigmoid in `f32`, for `f32` and half-precision accumulators.
pub(crate) fn stable_sigmoid_f32(z: f32) -> f32 {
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

    #[test]
    fn f32_uses_the_same_block_contract() {
        let xs: Vec<f32> = (0..257).map(|i| (i as f32) * 0.1 - 12.8).collect();
        let blocks: Vec<f32> = xs
            .chunks(BLOCK)
            .map(|c| c.iter().copied().fold(0.0, |a, b| a + b))
            .collect();
        assert_eq!(pairwise_sum(&xs), combine(blocks));
        assert_eq!(pairwise_sum(&xs), pairwise_sum_by(xs.len(), |i| xs[i]));
        let ys: Vec<f32> = xs.iter().map(|x| x * 0.5).collect();
        assert_eq!(
            pairwise_dot(&xs, &ys),
            pairwise_dot_strided(&xs, 0, 1, &ys, 0, 1, xs.len())
        );
    }
}
