//! MB02ED: solve X*T = B or T*X = B with an s.p.d. block Toeplitz matrix T (SSS-MB02ED).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cx::{mb02cx, TypeT};
use super::mb02cy::{mb02cy, Struct};
use crate::error::{Error, Result};
use crate::la::dpotrf::dpotrf;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dtrmm};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// MB02ED: solve `X*T = B` (`TypeT::Row`: `t` is the K-by-N*K first block row,
/// `b` is NRHS-by-N*K) or `T*X = B` (`TypeT::Col`: `t` is the N*K-by-K first
/// block column, `b` is N*K-by-NRHS). `b` is overwritten by X. If NRHS > 0, on
/// exit `t` holds the last block row / column of the Cholesky factor of inv(T).
/// Fails with INFO = 1 if T is not (numerically) positive definite.
/// Purpose: Solve block Toeplitz systems in O(K^3 N^2) by the Schur algorithm.
/// Reference: Req: SSS-MB02ED, plans/20261218_173616_complete-slicot-port.md
pub fn mb02ed(typet: TypeT, k: usize, n: usize, t: MatMut<'_, f64>, b: MatMut<'_, f64>) -> Result<()> {
    if typet == TypeT::Col {
        return mb02ed(TypeT::Row, k, n, t.transpose_mut(), b.transpose_mut());
    }
    let (mut t, mut b) = (t, b);
    let nk = n * k;
    if t.nrows() != k || t.ncols() != nk {
        return Err(Error::IllegalArgument("T"));
    }
    if b.ncols() != nk {
        return Err(Error::IllegalArgument("B"));
    }
    let nrhs = b.nrows();
    if k.min(n).min(nrhs) == 0 {
        return Ok(());
    }
    let not_pd = || Error::Computation { info: 1, reason: "the block Toeplitz matrix is not (numerically) positive definite" };
    dpotrf(Uplo::Upper, t.as_mut().submatrix_mut(0, 0, k, k)).map_err(|_| not_pd())?;
    let u = t.as_ref().submatrix(0, 0, k, k).to_owned();
    if n > 1 {
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, u.as_ref(), t.as_mut().subcols_mut(k, nk - k));
    }
    // First Schur step and B := -B on the trailing part.
    dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, u.as_ref(), b.as_mut().subcols_mut(0, k));
    if n > 1 {
        let b0 = b.as_ref().subcols(0, k).to_owned();
        dgemm(Trans::No, Trans::No, 1.0, b0.as_ref(), t.as_ref().subcols(k, nk - k), -1.0, b.as_mut().subcols_mut(k, nk - k));
    }
    // Negative parts of the generator and the inverse generator.
    let mut dw = Mat::<f64>::zeros(k, nk);
    dw.as_mut().subcols_mut(0, k).copy_from(Mat::<f64>::identity(k, k));
    dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, u.as_ref(), dw.as_mut().subcols_mut(0, k));
    if n > 1 {
        dw.as_mut().subcols_mut(k, nk - k).copy_from(t.as_ref().subcols(k, nk - k));
    }
    let last = (n - 1) * k;
    t.as_mut().subcols_mut(last, k).copy_from(dw.as_ref().subcols(0, k));
    let tl = t.as_ref().subcols(last, k).to_owned();
    dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, tl.as_ref(), b.as_mut().subcols_mut(0, k));

    for i in 2..=n {
        let startr = (i - 1) * k;
        let starti = (n - i) * k;
        let cs = mb02cx(TypeT::Row, t.as_mut().subcols_mut(0, k), dw.as_mut().subcols_mut(startr, k))
            .map_err(|_| not_pd())?;
        let h = dw.as_ref().subcols(startr, k).to_owned();
        mb02cy(TypeT::Row, Struct::None, t.as_mut().subcols_mut(k, (n - i) * k), dw.as_mut().subcols_mut(i * k, nk - i * k), h.as_ref(), &cs)?;
        // Block Gaussian elimination of the i-th block of B.
        let u = t.as_ref().subcols(0, k).to_owned();
        dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, -1.0, u.as_ref(), b.as_mut().subcols_mut(startr, k));
        let bi = b.as_ref().subcols(startr, k).to_owned();
        if n > i {
            dgemm(Trans::No, Trans::No, 1.0, bi.as_ref(), t.as_ref().subcols(k, (n - i) * k), 1.0, b.as_mut().subcols_mut(startr + k, (n - i) * k));
        }
        // Hyperbolic transformations on the negative generator.
        t.as_mut().subcols_mut(starti, k).fill(0.0);
        mb02cy(TypeT::Row, Struct::None, t.as_mut().subcols_mut(starti, (i - 1) * k), dw.as_mut().subcols_mut(0, (i - 1) * k), h.as_ref(), &cs)?;
        // The block of dw is both the transformation container and the new block.
        mb02cy(TypeT::Row, Struct::Triangular, t.as_mut().subcols_mut(last, k), dw.as_mut().subcols_mut(startr, k), h.as_ref(), &cs)?;
        dgemm(Trans::No, Trans::No, 1.0, bi.as_ref(), t.as_ref().subcols(starti, (i - 1) * k), 1.0, b.as_mut().subcols_mut(0, (i - 1) * k));
        let tl = t.as_ref().subcols(last, k).to_owned();
        dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, tl.as_ref(), b.as_mut().subcols_mut(startr, k));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn toeplitz_col(col: &Mat<f64>, k: usize) -> Mat<f64> {
        let nk = col.nrows();
        Mat::from_fn(nk, nk, |i, j| {
            let (bi, bj) = (i / k, j / k);
            if bi >= bj { col[((bi - bj) * k + i % k, j % k)] } else { col[((bj - bi) * k + j % k, i % k)] }
        })
    }

    #[test]
    fn col_and_row_solve() {
        let col = mat![[3.0, 1.0], [1.0, 4.0], [0.1, 0.4], [0.1, 0.1], [0.2, 0.04], [0.05, 0.2]];
        let tt = toeplitz_col(&col, 2);
        let b = Mat::from_fn(6, 2, |i, j| (i + 2 * j) as f64 - 1.5);
        let mut x = b.clone();
        let mut t = col.clone();
        mb02ed(TypeT::Col, 2, 3, t.as_mut(), x.as_mut()).unwrap();
        assert!((&tt * &x - &b).norm_max() < 1e-13);
        let mut xr = b.transpose().to_owned();
        let mut tr = col.transpose().to_owned();
        mb02ed(TypeT::Row, 2, 3, tr.as_mut(), xr.as_mut()).unwrap();
        assert!((&xr * &tt - b.transpose()).norm_max() < 1e-13);
        let mut bad = mat![[1.0], [2.0]];
        let mut bb = mat![[1.0], [1.0]];
        assert!(matches!(mb02ed(TypeT::Col, 1, 2, bad.as_mut(), bb.as_mut()), Err(Error::Computation { info: 1, .. })));
        assert!(matches!(mb02ed(TypeT::Col, 1, 3, bad.as_mut(), bb.as_mut()), Err(Error::IllegalArgument("T"))));
    }
}
