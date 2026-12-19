//! ZGECON: reciprocal 1-norm condition number of a complex matrix from its LU factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::zgetrs::{zsolve, ZTrans};
use crate::la::zlacn2::zlacn2;
use faer::{c64, MatRef};

/// ZGECON ('1'): estimate `1 / (||A||_1 * ||inv(A)||_1)` from the ZGETRF
/// factors `lu` (pivots are not needed) and `anorm = ||A||_1`.
/// Purpose: Singularity test for TC05AD.
/// Rationale: ZLATRS scaling only matters near overflow, so plain solves are used.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn zgecon(lu: MatRef<'_, c64>, anorm: f64) -> f64 {
    let n = lu.nrows();
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 || anorm.is_nan() {
        return if anorm.is_nan() { anorm } else { 0.0 };
    }
    // Only the triangular factors enter the LAPACK estimate (no row swaps).
    let ident: Vec<usize> = (0..n).collect();
    let est = zlacn2(n, |kase, x| {
        zsolve(if kase == 1 { ZTrans::No } else { ZTrans::Conj }, lu, &ident, x);
        true
    });
    match est {
        Some(v) if v != 0.0 => (1.0 / v) / anorm,
        _ => 0.0,
    }
}

/// ZLANGE('1'): maximum absolute column sum of a complex matrix.
pub fn zlange_one(a: MatRef<'_, c64>) -> f64 {
    (0..a.ncols()).map(|j| (0..a.nrows()).map(|i| a[(i, j)].norm()).sum::<f64>()).fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::zgetrf::zgetrf;
    use faer::Mat;

    #[test]
    fn diagonal_condition() {
        let mut a = Mat::<c64>::zeros(2, 2);
        a[(0, 0)] = c64::new(0.0, 4.0);
        a[(1, 1)] = c64::new(1.0, 0.0);
        let anorm = zlange_one(a.as_ref());
        zgetrf(a.as_mut());
        assert!((zgecon(a.as_ref(), anorm) - 0.25).abs() < 1e-15);
    }
}
