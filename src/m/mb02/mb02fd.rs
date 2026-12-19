//! MB02FD: incomplete Cholesky (ICC) factor of an s.p.d. block Toeplitz matrix (SSS-MB02FD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cx::{mb02cx, TypeT};
use super::mb02cy::{mb02cy, Struct};
use crate::error::{Error, Result};
use crate::la::aux::dlacpy;
use crate::la::dpotrf::dpotrf;
use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::MatMut;

/// MB02FD: compute `s` further block rows / columns of the ICC factor R of a
/// block Toeplitz matrix with block size `k` and `n` blocks, `p` of them done.
///
/// `TypeT::Row` (R upper trapezoidal; `TypeT::Col` is the transpose):
/// `t` is K-by-N*K if `p == 0` (the first block row on entry) and
/// K-by-(N-P+1)*K if `p > 0` (the array of the previous call at the same
/// offset as `r`, as the Fortran code indexes it). On exit it holds the
/// Cholesky factor of T(1:K,1:K), the Householder information, and the
/// negative generator of the Schur complement.
/// `r` is S*K-by-N*K if `p == 0` (output) and (S+1)*K-by-(N-P+1)*K if `p > 0`
/// (its first K rows are the last ICC block row of the previous call).
/// The strictly lower trapezoidal part of `r` is not referenced.
/// Fails with INFO = 1 if the leading (P+S)*K part is not (numerically) s.p.d.
/// Purpose: Build the ICC factor incrementally, a few block rows per call.
/// Reference: Req: SSS-MB02FD, plans/20261218_173616_complete-slicot-port.md
pub fn mb02fd(typet: TypeT, k: usize, n: usize, p: usize, s: usize, t: MatMut<'_, f64>, r: MatMut<'_, f64>) -> Result<()> {
    if typet == TypeT::Col {
        return mb02fd(TypeT::Row, k, n, p, s, t.transpose_mut(), r.transpose_mut());
    }
    let (mut t, mut r) = (t, r);
    if p > n {
        return Err(Error::IllegalArgument("P"));
    }
    if s > n - p {
        return Err(Error::IllegalArgument("S"));
    }
    let ncols = if p == 0 { n * k } else { (n - p + 1) * k };
    if t.nrows() != k || t.ncols() != ncols {
        return Err(Error::IllegalArgument("T"));
    }
    let nrows = if p == 0 { s * k } else { (s + 1) * k };
    if r.nrows() != nrows || r.ncols() != ncols {
        return Err(Error::IllegalArgument("R"));
    }
    if k.min(n).min(s) == 0 {
        return Ok(());
    }
    let not_pd = || Error::Computation { info: 1, reason: "the block Toeplitz matrix is not (numerically) positive definite" };
    let (st, mut countr) = if p == 0 {
        dpotrf(Uplo::Upper, t.as_mut().submatrix_mut(0, 0, k, k)).map_err(|_| not_pd())?;
        if n > 1 {
            let u = t.as_ref().submatrix(0, 0, k, k).to_owned();
            dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, u.as_ref(), t.as_mut().subcols_mut(k, (n - 1) * k));
        }
        dlacpy(Part::Upper, t.as_ref(), r.as_mut().subrows_mut(0, k));
        if s == 1 {
            return Ok(());
        }
        (2, (n - 1) * k)
    } else {
        (1, (n - p) * k)
    };
    let mut startr = 0;
    for _ in st..=s {
        let src = r.as_ref().submatrix(startr, startr, k, countr).to_owned();
        dlacpy(Part::Upper, src.as_ref(), r.as_mut().submatrix_mut(startr + k, startr + k, k, countr));
        startr += k;
        countr -= k;
        let cs = mb02cx(TypeT::Row, r.as_mut().submatrix_mut(startr, startr, k, k), t.as_mut().subcols_mut(startr, k))
            .map_err(|_| not_pd())?;
        let h = t.as_ref().subcols(startr, k).to_owned();
        mb02cy(
            TypeT::Row,
            Struct::None,
            r.as_mut().submatrix_mut(startr, startr + k, k, countr),
            t.as_mut().subcols_mut(startr + k, countr),
            h.as_ref(),
            &cs,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn full_factor_and_incremental_agree() {
        let row = mat![[3.0, 1.0, 0.1, 0.1, 0.2, 0.05], [1.0, 4.0, 0.4, 0.1, 0.04, 0.2]];
        let (k, n) = (2, 3);
        let tt = Mat::from_fn(6, 6, |i, j| {
            let (bi, bj) = (i / k, j / k);
            if bj >= bi { row[(i % k, (bj - bi) * k + j % k)] } else { row[(j % k, (bi - bj) * k + i % k)] }
        });
        let mut t = row.clone();
        let mut r = Mat::<f64>::zeros(6, 6);
        mb02fd(TypeT::Row, k, n, 0, 3, t.as_mut(), r.as_mut()).unwrap();
        let u = Mat::from_fn(6, 6, |i, j| if i <= j { r[(i, j)] } else { 0.0 });
        assert!((u.transpose() * &u - &tt).norm_max() < 1e-13);
        // Same factor with one block row per call, column form.
        let mut tc = row.transpose().to_owned();
        let mut rc = Mat::<f64>::zeros(6, 6);
        mb02fd(TypeT::Col, k, n, 0, 1, tc.as_mut(), rc.as_mut().subcols_mut(0, 2)).unwrap();
        mb02fd(TypeT::Col, k, n, 1, 1, tc.as_mut(), rc.as_mut().subcols_mut(0, 4)).unwrap();
        let mut tc2 = tc.as_ref().subrows(2, 4).to_owned();
        mb02fd(TypeT::Col, k, n, 2, 1, tc2.as_mut(), rc.as_mut().submatrix_mut(2, 2, 4, 4)).unwrap();
        for j in 0..6 {
            for i in j..6 {
                assert!((rc[(i, j)] - r[(j, i)]).abs() < 1e-13, "({i},{j})");
            }
        }
        let mut bad = mat![[1.0, 2.0]];
        let mut rb = Mat::<f64>::zeros(2, 2);
        assert!(matches!(mb02fd(TypeT::Row, 1, 2, 0, 2, bad.as_mut(), rb.as_mut()), Err(Error::Computation { info: 1, .. })));
        assert!(matches!(mb02fd(TypeT::Row, 1, 2, 0, 3, bad.as_mut(), rb.as_mut()), Err(Error::IllegalArgument("S"))));
    }
}
