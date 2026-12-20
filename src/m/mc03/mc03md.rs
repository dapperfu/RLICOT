//! MC03MD: real polynomial matrix operation `P(x) = P1(x) * P2(x) + alpha * P(x)` (SSS-MC03MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::simd;
use faer::{Mat, MatRef};

/// MC03MD: compute `P3(x) := P1(x) * P2(x) + alpha * P3(x)`.
///
/// A polynomial matrix is a slice of coefficient matrices, `p[k]` being the
/// coefficient of `x^k`; its degree is `len - 1` and an empty slice is the
/// zero polynomial (degree -1). `p1` has `rp1`-by-`cp1` coefficients, `p2`
/// `cp1`-by-`cp2`, and `p3` `rp1`-by-`cp2`.
///
/// On exit `p3` holds the result with its exact degree (leading zero
/// coefficients removed, empty if the result is zero). As in the Fortran,
/// when `rp1 = 0` or `cp2 = 0` `p3` is returned unchanged.
///
/// Purpose: Multiply and accumulate polynomial matrices without workspace or leading dimensions.
/// Rationale: A Vec of coefficients carries the degree that the Fortran passes as DP3.
/// Reference: Req: SSS-MC03MD, plans/20261218_173616_complete-slicot-port.md
pub fn mc03md(
    rp1: usize,
    cp1: usize,
    cp2: usize,
    alpha: f64,
    p1: &[MatRef<'_, f64>],
    p2: &[MatRef<'_, f64>],
    p3: &mut Vec<Mat<f64>>,
) -> Result<()> {
    if p1.iter().any(|c| c.nrows() != rp1 || c.ncols() != cp1) {
        return Err(Error::IllegalArgument("P1"));
    }
    if p2.iter().any(|c| c.nrows() != cp1 || c.ncols() != cp2) {
        return Err(Error::IllegalArgument("P2"));
    }
    if p3.iter().any(|c| c.nrows() != rp1 || c.ncols() != cp2) {
        return Err(Error::IllegalArgument("P3"));
    }
    if rp1 == 0 || cp2 == 0 {
        return Ok(());
    }
    if alpha == 0.0 {
        p3.clear();
    }
    for c in p3.iter_mut() {
        for j in 0..cp2 {
            for i in 0..rp1 {
                c[(i, j)] *= alpha;
            }
        }
    }
    if p1.is_empty() || p2.is_empty() || cp1 == 0 {
        return Ok(());
    }
    let deg = p1.len() + p2.len() - 1;
    while p3.len() < deg {
        p3.push(Mat::zeros(rp1, cp2));
    }
    for (k, a) in p1.iter().enumerate() {
        for (i, b) in p2.iter().enumerate() {
            let c = &mut p3[k + i];
            // Reference: plans/20261219_184953_simd-vectorization.md
            // Loop interchange: lanes over rows j; per-entry sum order is unchanged.
            let mut tmp = vec![0.0; rp1];
            for h in 0..cp2 {
                tmp.fill(0.0);
                for l in 0..cp1 {
                    simd::axpy(b[(l, h)], &simd::mat_col(a.as_ref(), l), &mut tmp);
                }
                simd::with_mat_col(c.as_mut(), h, |x| {
                    for (xi, ti) in x.iter_mut().zip(&tmp) {
                        *xi += ti;
                    }
                });
            }
        }
    }
    while p3.last().is_some_and(|c| (0..cp2).all(|j| (0..rp1).all(|i| c[(i, j)] == 0.0))) {
        p3.pop();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_polynomials() {
        // (1 + x) * (1 - x) + 2 * x^2 = 1 + x^2
        let p1 = [mat![[1.0]], mat![[1.0]]];
        let p2 = [mat![[1.0]], mat![[-1.0]]];
        let r1: Vec<_> = p1.iter().map(|m| m.as_ref()).collect();
        let r2: Vec<_> = p2.iter().map(|m| m.as_ref()).collect();
        let mut p3 = vec![mat![[0.0]], mat![[0.0]], mat![[1.0]]];
        mc03md(1, 1, 1, 2.0, &r1, &r2, &mut p3).unwrap();
        assert_eq!(p3.len(), 3);
        assert_eq!((p3[0][(0, 0)], p3[1][(0, 0)], p3[2][(0, 0)]), (1.0, 0.0, 1.0));
        // (1 + x)(1 - x) - (1 - x^2) = 0
        let mut p3 = vec![mat![[1.0]], mat![[0.0]], mat![[-1.0]]];
        mc03md(1, 1, 1, -1.0, &r1, &r2, &mut p3).unwrap();
        assert!(p3.is_empty());
        assert!(mc03md(2, 1, 1, 1.0, &r1, &r2, &mut p3).is_err());
    }
}
