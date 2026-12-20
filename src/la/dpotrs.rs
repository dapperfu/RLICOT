//! DPOTRS: solve A X = B with the Cholesky factor from DPOTRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::{dtrsv::trsv_slice, simd};
use crate::types::{Diag, Trans, Uplo};
use faer::{MatMut, MatRef};

/// DPOTRS: overwrites `b` with `A^{-1} b`, where the `uplo` triangle of `f`
/// holds `U` (`A = U^T U`) or `L` (`A = L L^T`) from DPOTRF. Only that
/// triangle of `f` is read.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dpotrs(uplo: Uplo, f: MatRef<'_, f64>, mut b: MatMut<'_, f64>) {
    let n = f.nrows();
    assert!(f.ncols() == n && b.nrows() == n);
    // Reference DPOTRS: two DTRSM solves, op(F) then the other op(F).
    let (first, second) = match uplo {
        Uplo::Upper => (Trans::Yes, Trans::No),
        Uplo::Lower => (Trans::No, Trans::Yes),
    };
    for c in 0..b.ncols() {
        simd::with_mat_col(b.as_mut(), c, |x| {
            trsv_slice(uplo, first, Diag::NonUnit, f, x, false);
            trsv_slice(uplo, second, Diag::NonUnit, f, x, false);
        });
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
