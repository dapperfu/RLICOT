//! MB02ID: least squares / minimum norm solutions with a full rank block Toeplitz matrix (SSS-MB02ID).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dorgqr::dorgqr;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::dgemm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Col, Mat, MatMut, MatRef};

/// Problems solved by MB02ID (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdJob {
    /// 'O': least squares solution of `min ||B - T X||`.
    O,
    /// 'U': minimum norm solution of `T^T X = C`.
    U,
    /// 'A': both.
    A,
}

/// Build the `m*k`-by-`n*l` block Toeplitz matrix from its first block
/// column `tc` (`m*k`-by-`l`) and the 2nd..n-th blocks `tr` (`k`-by-`(n-1)*l`)
/// of its first block row.
pub(crate) fn block_toeplitz(k: usize, l: usize, m: usize, n: usize, tc: MatRef<'_, f64>, tr: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(m * k, n * l, |r, c| {
        let (bi, ri, bj, cj) = (r / k, r % k, c / l, c % l);
        if bi >= bj {
            tc[((bi - bj) * k + ri, cj)]
        } else {
            tr[(ri, (bj - bi - 1) * l + cj)]
        }
    })
}

/// MB02ID: for the `m*k`-by-`n*l` block Toeplitz matrix T (`n*l <= m*k`,
/// full column rank) given by `tc` (`m*k`-by-`l`) and `tr`
/// (`k`-by-`(n-1)*l`), solves the least squares problem `min ||B - T X||`
/// (`IdJob::O`/`A`; `b` is `m*k`-by-`rb` on entry, the solution is
/// returned in its leading `n*l` rows) and/or the minimum norm problem
/// `T^T X = C` (`IdJob::U`/`A`; `c` is `m*k`-by-`rc`, its leading `n*l`
/// rows hold C on entry and it holds X on exit). An array not used by
/// `job` is not referenced. INFO = 1 (Computation) when T is numerically
/// rank deficient.
///
/// Purpose: Solve overdetermined and underdetermined block Toeplitz systems.
/// Rationale: Both solutions are unique for full rank T, so a Householder QR
/// of the explicit T gives the documented results (SRS-003) in place of the
/// Schur generator algorithm.
/// Reference: Req: SSS-MB02ID, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02id(
    job: IdJob,
    k: usize,
    l: usize,
    m: usize,
    n: usize,
    tc: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    c: MatMut<'_, f64>,
) -> Result<()> {
    let compo = matches!(job, IdJob::O | IdJob::A);
    let compu = matches!(job, IdJob::U | IdJob::A);
    let (mk, nl) = (m * k, n * l);
    if nl > mk {
        return Err(Error::IllegalArgument("N"));
    }
    if tc.nrows() != mk || tc.ncols() != l {
        return Err(Error::IllegalArgument("TC"));
    }
    if tr.nrows() != k || tr.ncols() != n.saturating_sub(1) * l {
        return Err(Error::IllegalArgument("TR"));
    }
    if compo && b.nrows() != mk {
        return Err(Error::IllegalArgument("B"));
    }
    if compu && c.nrows() != mk {
        return Err(Error::IllegalArgument("C"));
    }
    let compo = compo && nl > 0 && b.ncols() > 0;
    let mut c = c;
    if compu && (nl == 0 || c.ncols() == 0) {
        c.fill(0.0);
    }
    let compu = compu && nl > 0 && c.ncols() > 0;
    if !compo && !compu {
        return Ok(());
    }
    let mut a = block_toeplitz(k, l, m, n, tc, tr);
    let tau = dgeqrf(a.as_mut());
    let rmax = (0..nl).map(|i| a[(i, i)].abs()).fold(0.0, f64::max);
    if (0..nl).any(|i| a[(i, i)].abs() <= rmax * f64::EPSILON * mk as f64) {
        return Err(Error::Computation { info: 1, reason: "the Toeplitz matrix is numerically not of full rank" });
    }
    let r = a.as_ref().submatrix(0, 0, nl, nl).to_owned();
    let mut q = a.as_ref().subcols(0, nl).to_owned();
    dorgqr(q.as_mut(), Col::from_fn(nl, |i| tau[i]).as_ref());
    if compo {
        let mut b = b;
        let mut x = Mat::<f64>::zeros(nl, b.ncols());
        dgemm(Trans::Yes, Trans::No, 1.0, q.as_ref(), b.as_ref(), 0.0, x.as_mut());
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, r.as_ref(), x.as_mut());
        b.as_mut().subrows_mut(0, nl).copy_from(&x);
    }
    if compu {
        let mut y = c.as_ref().subrows(0, nl).to_owned();
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, r.as_ref(), y.as_mut());
        dgemm(Trans::No, Trans::No, 1.0, q.as_ref(), y.as_ref(), 0.0, c.as_mut());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_toeplitz_normal_equations() {
        let tc = mat![[2.0], [1.0], [0.5]];
        let tr = mat![[3.0]];
        let t = block_toeplitz(1, 1, 3, 2, tc.as_ref(), tr.as_ref());
        let mut b = mat![[1.0], [2.0], [3.0]];
        let b0 = b.clone();
        let mut c = mat![[1.0], [-1.0], [0.0]];
        mb02id(IdJob::A, 1, 1, 3, 2, tc.as_ref(), tr.as_ref(), b.as_mut(), c.as_mut()).unwrap();
        // Normal equations: T^T (B - T X) = 0.
        let res = &b0 - &t * b.as_ref().subrows(0, 2);
        let g = t.transpose() * &res;
        assert!(g.norm_max() < 1e-12);
        // T^T X = C on exit.
        let tx = t.transpose() * &c;
        assert!((tx[(0, 0)] - 1.0).abs() < 1e-12 && (tx[(1, 0)] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn rank_deficient_and_bad_args() {
        let tc = mat![[0.0], [0.0]];
        let tr = Mat::<f64>::zeros(1, 0);
        let mut b = mat![[1.0], [1.0]];
        let mut c = Mat::<f64>::zeros(2, 0);
        assert!(matches!(
            mb02id(IdJob::O, 1, 1, 2, 1, tc.as_ref(), tr.as_ref(), b.as_mut(), c.as_mut()),
            Err(Error::Computation { info: 1, .. })
        ));
        assert!(mb02id(IdJob::O, 1, 1, 1, 2, tc.as_ref(), tr.as_ref(), b.as_mut(), c.as_mut()).is_err());
    }
}
