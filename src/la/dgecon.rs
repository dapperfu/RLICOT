//! DGECON (NORM = '1') and DLANGE (NORM = '1'): 1-norm and reciprocal
//! condition estimate from LU factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use faer::MatRef;

/// DLANGE with NORM = '1': the maximum absolute column sum of `a`.
pub fn dlange_one(a: MatRef<'_, f64>) -> f64 {
    (0..a.ncols())
        .map(|j| (0..a.nrows()).map(|i| a[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// DGECON with NORM = '1': estimate of `1 / (||A||_1 * ||inv(A)||_1)` from
/// the DGETRF factors `lu` of square `A`, with `anorm = ||A||_1`.
/// Triangular solves are plain (DLATRS scaling against overflow is not needed
/// for the finite, nonsingular factors this is called with).
pub fn dgecon(lu: MatRef<'_, f64>, anorm: f64) -> f64 {
    let n = lu.nrows();
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 {
        return 0.0;
    }
    let ainvnm = dlacn2(n, |x, t| {
        if !t {
            // inv(U) * inv(L) * x
            for i in 0..n {
                for k in i + 1..n {
                    x[k] -= lu[(k, i)] * x[i];
                }
            }
            for i in (0..n).rev() {
                x[i] /= lu[(i, i)];
                for k in 0..i {
                    x[k] -= lu[(k, i)] * x[i];
                }
            }
        } else {
            // inv(L') * inv(U') * x
            for i in 0..n {
                for k in 0..i {
                    x[i] -= lu[(k, i)] * x[k];
                }
                x[i] /= lu[(i, i)];
            }
            for i in (0..n).rev() {
                for k in i + 1..n {
                    x[i] -= lu[(k, i)] * x[k];
                }
            }
        }
    });
    if ainvnm != 0.0 { (1.0 / ainvnm) / anorm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::linalg::solvers::DenseSolveCore;
    use faer::mat;

    #[test]
    fn condition() {
        let a = mat![[2.0, 0.0], [0.0, 0.5]];
        let anorm = dlange_one(a.as_ref());
        let mut lu = a.clone();
        dgetrf(lu.as_mut());
        assert_eq!(anorm, 2.0);
        assert!((dgecon(lu.as_ref(), anorm) - 0.25).abs() < 1e-15);
        let a = mat![[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let mut lu = a.clone();
        dgetrf(lu.as_mut());
        let inv = a.as_ref().partial_piv_lu().inverse();
        let exact = 1.0 / (dlange_one(a.as_ref()) * dlange_one(inv.as_ref()));
        assert!((dgecon(lu.as_ref(), dlange_one(a.as_ref())) - exact).abs() < 1e-12);
    }
}
