//! DGECON: reciprocal condition number of a general matrix from its LU factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dlange::Norm;
use crate::la::simd::{axpy, dot, mat_col};
use faer::MatRef;

/// DGECON: estimate `1 / (||A|| * ||inv(A)||)` in the 1-norm (`Norm::One`)
/// or infinity-norm (`Norm::Inf`) from the DGETRF factors `lu` and the norm
/// `anorm` of the original `A`.
/// Purpose: Condition estimate used by SLICOT to reject singular systems.
/// Rationale: DLATRS scaling only matters near overflow, so plain triangular
/// solves are used; results agree with LAPACK otherwise.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgecon(norm: Norm, lu: MatRef<'_, f64>, anorm: f64) -> f64 {
    let n = lu.nrows();
    assert_eq!(lu.ncols(), n);
    assert!(matches!(norm, Norm::One | Norm::Inf));
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 || anorm.is_nan() {
        return if anorm.is_nan() { anorm } else { 0.0 };
    }
    // inv(L) then inv(U), or inv(U^T) then inv(L^T).
    // Reference: plans/20261219_184953_simd-vectorization.md
    let solve = |x: &mut [f64], t: bool| {
        if !t {
            for j in 0..n {
                let c = mat_col(lu, j);
                let xj = x[j];
                axpy(-xj, &c[j + 1..], &mut x[j + 1..]);
            }
            for j in (0..n).rev() {
                let c = mat_col(lu, j);
                x[j] /= c[j];
                let xj = x[j];
                axpy(-xj, &c[..j], &mut x[..j]);
            }
        } else {
            for j in 0..n {
                let c = mat_col(lu, j);
                let s = dot(&c[..j], &x[..j]);
                x[j] = (x[j] - s) / c[j];
            }
            for j in (0..n).rev() {
                let c = mat_col(lu, j);
                x[j] -= dot(&c[j + 1..], &x[j + 1..]);
            }
        }
    };
    let one = norm == Norm::One;
    let ainvnm = dlacn2(n, |x, t| solve(x, t == one));
    if ainvnm != 0.0 { (1.0 / ainvnm) / anorm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use crate::la::dlange::dlange;
    use faer::mat;

    #[test]
    fn diagonal_condition() {
        let a = mat![[4.0, 0.0], [0.0, 1.0]];
        let mut lu = a.clone();
        dgetrf(lu.as_mut());
        let r = dgecon(Norm::One, lu.as_ref(), dlange(Norm::One, a.as_ref()));
        assert!((r - 0.25).abs() < 1e-15);
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut lu = a.clone();
        dgetrf(lu.as_mut());
        // ||A||_1 = 6, ||inv(A)||_1 = 3.5 (LAPACK's estimate is exact here).
        let r = dgecon(Norm::One, lu.as_ref(), 6.0);
        assert!((r - 1.0 / 21.0).abs() < 1e-15);
    }
}
