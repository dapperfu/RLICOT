//! MB02DD: update the Cholesky factor and the generator / inverse Cholesky
//! factor of an s.p.d. block Toeplitz matrix by further blocks (SSS-MB02DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cx::{mb02cx, TypeT};
use super::mb02cy::{mb02cy, Struct};
use crate::error::{Error, Result};
use crate::la::aux::dlacpy;
use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// Output selection of MB02DD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DdJob {
    /// 'R': update the generator G and compute the new part of R.
    Generator,
    /// 'A': as `Generator`, and also compute the new part of L.
    All,
    /// 'O': only compute the new part of R (G and L are not referenced).
    CholeskyOnly,
}

/// MB02DD: extend a block Toeplitz Cholesky factorization by `m` blocks.
///
/// Shapes (`TypeT::Row` / `TypeT::Col`; the column form is the transpose):
/// `ta` K-by-M*K / M*K-by-K, the new blocks; on exit the Householder
/// information so that `[T TA]` / `[T; TA]` is the new `t` of a later call.
/// `t` K-by-N*K / N*K-by-K, the MB02CD transformation information.
/// `g` 2K-by-(N+M)K / (N+M)K-by-2K, the inverse generator (not referenced for
/// `DdJob::CholeskyOnly`). `r` (N+M)K-by-M*K / M*K-by-(N+M)K: on entry rows /
/// columns K.. of the first K columns / rows hold the previous last block
/// column / row of R; on exit the last M*K columns / rows of R.
/// `l` M*K-by-(N+M)K / (N+M)K-by-M*K, output for `DdJob::All` only.
/// `cs` length >= 3(N+M-1)K: entries 0..3(N-1)K are input, the rest output.
/// Fails with INFO = 1 if the extended matrix is not (numerically) s.p.d.
/// Purpose: Add M blocks to a Toeplitz factorization without refactoring.
/// Reference: Req: SSS-MB02DD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02dd(
    job: DdJob,
    typet: TypeT,
    k: usize,
    m: usize,
    n: usize,
    ta: MatMut<'_, f64>,
    t: MatRef<'_, f64>,
    g: MatMut<'_, f64>,
    r: MatMut<'_, f64>,
    l: MatMut<'_, f64>,
    cs: &mut [f64],
) -> Result<()> {
    if typet == TypeT::Col {
        return mb02dd(
            job,
            TypeT::Row,
            k,
            m,
            n,
            ta.transpose_mut(),
            t.transpose(),
            g.transpose_mut(),
            r.transpose_mut(),
            l.transpose_mut(),
            cs,
        );
    }
    let (mut ta, mut g, mut r, mut l) = (ta, g, r, l);
    let compl = job == DdJob::All;
    let compg = compl || job == DdJob::Generator;
    let (nk, mk) = (n * k, m * k);
    if ta.nrows() != k || ta.ncols() != mk {
        return Err(Error::IllegalArgument("TA"));
    }
    if t.nrows() != k || t.ncols() != nk {
        return Err(Error::IllegalArgument("T"));
    }
    if compg && (g.nrows() != 2 * k || g.ncols() != nk + mk) {
        return Err(Error::IllegalArgument("G"));
    }
    if r.nrows() != nk + mk || r.ncols() != mk {
        return Err(Error::IllegalArgument("R"));
    }
    if compl && (l.nrows() != mk || l.ncols() != nk + mk) {
        return Err(Error::IllegalArgument("L"));
    }
    if cs.len() < 3 * (n + m).saturating_sub(1) * k {
        return Err(Error::IllegalArgument("CS"));
    }
    if k.min(n).min(m) == 0 {
        return Ok(());
    }
    let not_pd = Error::Computation { info: 1, reason: "the block Toeplitz matrix is not (numerically) positive definite" };

    dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, t.submatrix(0, 0, k, k), ta.as_mut());

    if compg {
        g.as_mut().submatrix_mut(0, nk, k, mk).fill(0.0);
        if n > 1 {
            let src = g.as_ref().submatrix(k, k, k, nk - k).to_owned();
            g.as_mut().submatrix_mut(k, k + mk, k, nk - k).copy_from(&src);
        }
        g.as_mut().submatrix_mut(k, k, k, mk).fill(0.0);
    }
    r.as_mut().submatrix_mut(0, 0, k, mk).copy_from(ta.as_ref());

    // Apply the stored transformations on the new columns.
    for i in 2..=n {
        let startr = (i - 1) * k;
        let startt = 3 * (i - 2) * k;
        let src = r.as_ref().submatrix(startr - k, 0, k, mk - k).to_owned();
        r.as_mut().submatrix_mut(startr, k, k, mk - k).copy_from(&src);
        mb02cy(
            TypeT::Row,
            Struct::None,
            r.as_mut().submatrix_mut(startr, 0, k, mk),
            ta.as_mut(),
            t.submatrix(0, startr, k, k),
            &cs[startt..startt + 3 * k],
        )?;
    }

    // M further Schur steps.
    for i in 1..=m {
        let startt = 3 * (n + i - 2) * k;
        let starti = (m - i + 1) * k;
        let startr = (n + i - 1) * k;
        if i == 1 {
            let src = r.as_ref().submatrix(startr - k, 0, k, mk - k).to_owned();
            r.as_mut().submatrix_mut(startr, k, k, mk - k).copy_from(&src);
        } else {
            let w = (m - i + 1) * k;
            let src = r.as_ref().submatrix(startr - k, (i - 2) * k, k, w).to_owned();
            dlacpy(Part::Upper, src.as_ref(), r.as_mut().submatrix_mut(startr, (i - 1) * k, k, w));
        }
        let c = (i - 1) * k;
        let csi = mb02cx(
            TypeT::Row,
            r.as_mut().submatrix_mut(startr, c, k, k),
            ta.as_mut().submatrix_mut(0, c, k, k),
        )
        .map_err(|_| not_pd.clone())?;
        cs[startt..startt + 3 * k].copy_from_slice(&csi);
        let hm = ta.as_ref().submatrix(0, c, k, k).to_owned();
        let h = hm.as_ref();
        if m > i {
            let ta_r = ta.as_mut().subcols_mut(i * k, mk - i * k);
            mb02cy(TypeT::Row, Struct::None, r.as_mut().submatrix_mut(startr, i * k, k, mk - i * k), ta_r, h, &csi)?;
        }
        if compg {
            let (g_top, g_bot) = g.as_mut().split_at_row_mut(k);
            let (mut g_top, mut g_bot) = (g_top, g_bot);
            mb02cy(
                TypeT::Row,
                Struct::Triangular,
                g_bot.as_mut().submatrix_mut(0, 0, k, k),
                g_top.as_mut().submatrix_mut(0, startr, k, k),
                h,
                &csi,
            )?;
            let w = (n + i - 1) * k;
            mb02cy(
                TypeT::Row,
                Struct::None,
                g_bot.as_mut().submatrix_mut(0, starti, k, w),
                g_top.as_mut().submatrix_mut(0, 0, k, w),
                h,
                &csi,
            )?;
            if compl {
                l.as_mut().submatrix_mut(c, 0, k, w).copy_from(g_bot.as_ref().submatrix(0, starti, k, w));
                dlacpy(Part::Lower, g_bot.as_ref().submatrix(0, 0, k, k), l.as_mut().submatrix_mut(c, startr, k, k));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dpotrf::dpotrf;
    use faer::Mat;

    /// Block Toeplitz matrix from its first block row (symmetric).
    fn toeplitz(row: &Mat<f64>, k: usize) -> Mat<f64> {
        let nk = row.ncols();
        Mat::from_fn(nk, nk, |i, j| {
            let (bi, bj) = (i / k, j / k);
            if bj >= bi {
                row[(i % k, (bj - bi) * k + j % k)]
            } else {
                row[(j % k, (bi - bj) * k + i % k)]
            }
        })
    }

    /// N = 1 state as MB02CD leaves it: T = U, R = U, G = [inv(U^T); inv(U^T)] (lower).
    fn start(row: &Mat<f64>, k: usize) -> (Mat<f64>, Mat<f64>) {
        let mut u = row.submatrix(0, 0, k, k).to_owned();
        dpotrf(Uplo::Upper, u.as_mut()).unwrap();
        let mut gi = Mat::<f64>::identity(k, k);
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, u.as_ref(), gi.as_mut());
        (u, gi)
    }

    #[test]
    fn row_update_reproduces_cholesky() {
        let k = 2;
        let row = faer::mat![
            [3.0, 1.0, 0.1, 0.1, 0.2, 0.05, 0.1, 0.04],
            [1.0, 4.0, 0.4, 0.1, 0.04, 0.2, 0.03, 0.02]
        ];
        let m = 3;
        let (u, gi) = start(&row, k);
        let mut ta = row.submatrix(0, k, k, m * k).to_owned();
        let mut g = Mat::<f64>::zeros(2 * k, (1 + m) * k);
        for j in 0..k {
            for i in j..k {
                g[(i, j)] = gi[(i, j)];
                g[(k + i, j)] = gi[(i, j)];
            }
        }
        let mut r = Mat::<f64>::zeros((1 + m) * k, m * k);
        r.as_mut().submatrix_mut(k, 0, k, k).copy_from(&u);
        let mut l = Mat::<f64>::zeros(m * k, (1 + m) * k);
        let mut cs = vec![0.0; 3 * m * k];
        mb02dd(DdJob::All, TypeT::Row, k, m, 1, ta.as_mut(), u.as_ref(), g.as_mut(), r.as_mut(), l.as_mut(), &mut cs)
            .unwrap();
        let nk = (1 + m) * k;
        let full = Mat::from_fn(nk, nk, |i, j| {
            if j < k {
                if i <= j { u[(i, j)] } else { 0.0 }
            } else if i <= j {
                r[(i, j - k)]
            } else {
                0.0
            }
        });
        let tt = toeplitz(&row, k);
        let rtr: Mat<f64> = full.transpose() * &full;
        assert!((&rtr - &tt).norm_max() < 1e-13);
        // L is the lower Cholesky factor of the inverse: L T L^T = I.
        let lf = Mat::from_fn(nk, nk, |i, j| {
            if i < k {
                if j <= i { gi[(i, j)] } else { 0.0 }
            } else if j <= i {
                l[(i - k, j)]
            } else {
                0.0
            }
        });
        let id: Mat<f64> = &lf * &tt * lf.transpose();
        assert!((&id - Mat::<f64>::identity(nk, nk)).norm_max() < 1e-13);
    }

    #[test]
    fn col_is_transpose_of_row_and_errors() {
        let k = 1;
        let row = faer::mat![[2.0, 0.5, 0.25]];
        let (u, _) = start(&row, k);
        let mut ta = row.submatrix(0, 1, 1, 2).to_owned();
        let mut tac = ta.transpose().to_owned();
        let mut r = Mat::<f64>::zeros(3, 2);
        r[(1, 0)] = u[(0, 0)];
        let mut rc = r.transpose().to_owned();
        let mut cs = vec![0.0; 6];
        let mut csc = vec![0.0; 6];
        let e = Mat::<f64>::zeros(0, 0);
        mb02dd(DdJob::CholeskyOnly, TypeT::Row, 1, 2, 1, ta.as_mut(), u.as_ref(), e.clone().as_mut(), r.as_mut(), e.clone().as_mut(), &mut cs)
            .unwrap();
        mb02dd(DdJob::CholeskyOnly, TypeT::Col, 1, 2, 1, tac.as_mut(), u.as_ref(), e.clone().as_mut(), rc.as_mut(), e.clone().as_mut(), &mut csc)
            .unwrap();
        assert_eq!(r.transpose().to_owned(), rc);
        assert_eq!(cs, csc);
        let mut bad = faer::mat![[5.0, 5.0]];
        let mut r = Mat::<f64>::zeros(3, 2);
        r[(1, 0)] = u[(0, 0)];
        let res = mb02dd(DdJob::CholeskyOnly, TypeT::Row, 1, 2, 1, bad.as_mut(), u.as_ref(), e.clone().as_mut(), r.as_mut(), e.clone().as_mut(), &mut cs);
        assert!(matches!(res, Err(Error::Computation { info: 1, .. })));
        let res = mb02dd(DdJob::CholeskyOnly, TypeT::Row, 1, 2, 1, bad.as_mut(), u.as_ref(), e.clone().as_mut(), r.as_mut(), e.clone().as_mut(), &mut cs[..2]);
        assert!(matches!(res, Err(Error::IllegalArgument("CS"))));
    }
}
