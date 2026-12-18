//! DGETRS: solve with the LU factors from DGETRF.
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

/// DGETRS: `b = op(A)^-1 * b`, where `lu` and `ipiv` are DGETRF's output for A.
pub fn dgetrs(trans: Trans, lu: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) {
    let n = lu.nrows();
    assert!(lu.ncols() == n && b.nrows() == n && ipiv.len() == n);
    if n == 0 || b.ncols() == 0 {
        return;
    }
    if trans == Trans::No {
        for (i, &p) in ipiv.iter().enumerate() {
            swap_rows(&mut b, i, p);
        }
        dtrsm(Side::Left, Uplo::Lower, Trans::No, Diag::Unit, 1.0, lu, b.as_mut());
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, lu, b.as_mut());
    } else {
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, lu, b.as_mut());
        dtrsm(Side::Left, Uplo::Lower, Trans::Yes, Diag::Unit, 1.0, lu, b.as_mut());
        for (i, &p) in ipiv.iter().enumerate().rev() {
            swap_rows(&mut b, i, p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::{mat, Mat};

    #[test]
    fn solves() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let b0 = mat![[1.0, 0.0], [2.0, -1.0], [3.0, 5.0]];
        let mut lu = a.clone();
        let (ipiv, _) = dgetrf(lu.as_mut());
        let mut x = b0.clone();
        dgetrs(Trans::No, lu.as_ref(), &ipiv, x.as_mut());
        assert!((&a * &x - &b0).norm_max() < 1e-13);
        let mut y = b0.clone();
        dgetrs(Trans::Yes, lu.as_ref(), &ipiv, y.as_mut());
        let r: Mat<f64> = a.transpose() * &y - &b0;
        assert!(r.norm_max() < 1e-13);
    }
}
