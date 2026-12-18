//! DPOTRS: solve A X = B with the Cholesky factor from DPOTRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::{MatMut, MatRef};

/// DPOTRS: overwrites `b` with `A^{-1} b`, where the `uplo` triangle of `f`
/// holds `U` (`A = U^T U`) or `L` (`A = L L^T`) from DPOTRF. Only that
/// triangle of `f` is read.
pub fn dpotrs(uplo: Uplo, f: MatRef<'_, f64>, mut b: MatMut<'_, f64>) {
    let n = f.nrows();
    assert!(f.ncols() == n && b.nrows() == n);
    // g(i, k) is the lower factor G with A = G G^T.
    let g = |i: usize, k: usize| match uplo {
        Uplo::Upper => f[(k, i)],
        Uplo::Lower => f[(i, k)],
    };
    for c in 0..b.ncols() {
        for i in 0..n {
            let mut s = b[(i, c)];
            for k in 0..i {
                s -= g(i, k) * b[(k, c)];
            }
            b[(i, c)] = s / g(i, i);
        }
        for i in (0..n).rev() {
            let mut s = b[(i, c)];
            for k in i + 1..n {
                s -= g(k, i) * b[(k, c)];
            }
            b[(i, c)] = s / g(i, i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dpotrf::dpotrf;
    use faer::{mat, Mat};

    #[test]
    fn solves() {
        let a = mat![[4.0, 2.0, -2.0], [2.0, 10.0, 2.0], [-2.0, 2.0, 6.0]];
        let x = mat![[1.0, 0.5], [-2.0, 1.0], [3.0, 0.0]];
        let b: Mat<f64> = &a * &x;
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let mut f = a.clone();
            dpotrf(uplo, f.as_mut()).unwrap();
            let mut y = b.clone();
            dpotrs(uplo, f.as_ref(), y.as_mut());
            assert!((&y - &x).norm_max() < 1e-13);
        }
    }
}
