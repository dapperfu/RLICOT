//! DGETRS: solve with the LU factors of DGETRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

fn swap_rows(b: &mut MatMut<'_, f64>, i: usize, p: usize) {
    if i != p {
        for c in 0..b.ncols() {
            let t = b[(i, c)];
            b[(i, c)] = b[(p, c)];
            b[(p, c)] = t;
        }
    }
}

/// Purpose: DGETRS: overwrite `b` with the solution of `op(A) X = B`, where
/// `af` and the 0-based `ipiv` are the output of DGETRF for A.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgetrs(trans: Trans, af: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) {
    let n = af.nrows();
    if n == 0 || b.ncols() == 0 {
        return;
    }
    if trans == Trans::No {
        for i in 0..n {
            swap_rows(&mut b, i, ipiv[i]);
        }
        dtrsm(Side::Left, Uplo::Lower, Trans::No, Diag::Unit, 1.0, af, b.as_mut());
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, af, b.as_mut());
    } else {
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, af, b.as_mut());
        dtrsm(Side::Left, Uplo::Lower, Trans::Yes, Diag::Unit, 1.0, af, b.as_mut());
        for i in (0..n).rev() {
            swap_rows(&mut b, i, ipiv[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::{mat, Mat};

    #[test]
    fn solves_both_forms() {
        let a = mat![[1.0, 2.0, 0.5], [4.0, 3.0, -1.0], [2.0, -1.0, 5.0]];
        let x = mat![[1.0, 2.0], [-1.0, 0.5], [3.0, 1.0]];
        let mut af = a.clone();
        let (ipiv, _) = dgetrf(af.as_mut());
        let mut b: Mat<f64> = &a * &x;
        dgetrs(Trans::No, af.as_ref(), &ipiv, b.as_mut());
        assert!((&b - &x).norm_max() < 1e-13);
        let mut b: Mat<f64> = a.transpose() * &x;
        dgetrs(Trans::Yes, af.as_ref(), &ipiv, b.as_mut());
        assert!((&b - &x).norm_max() < 1e-13);
    }
}
