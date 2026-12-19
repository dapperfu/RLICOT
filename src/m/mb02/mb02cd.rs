//! MB02CD: Cholesky factor and inverse generator of an s.p.d. block Toeplitz matrix (SSS-MB02CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlacpy, dlaset};
use crate::la::dpotrf::dpotrf;
use crate::la::dtrsm::dtrsm;
use crate::m::mb02::mb02cx::{mb02cx, TypeT};
use crate::m::mb02::mb02cy::{mb02cy, Struct};
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Requested outputs of MB02CD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Job {
    /// 'G': generator of the inverse only.
    G,
    /// 'R': generator and Cholesky factor R of T.
    R,
    /// 'L': generator and Cholesky factor L of inv(T).
    L,
    /// 'A': generator, L and R.
    A,
    /// 'O': Cholesky factor R of T only.
    O,
}

/// Results of MB02CD; entries not requested by `Job` are `None`.
#[derive(Debug, Clone)]
pub struct Mb02cdOut {
    /// 2K-by-NK / NK-by-2K generator array (see the Fortran G argument).
    pub g: Option<Mat<f64>>,
    /// NK-by-NK upper / lower Cholesky factor of T (other triangle zero).
    pub r: Option<Mat<f64>>,
    /// NK-by-NK lower / upper Cholesky factor of inv(T) (other triangle zero).
    pub l: Option<Mat<f64>>,
    /// Transformation information, length 3(N-1)K, for MB02DD.
    pub cs: Vec<f64>,
}

/// MB02CD: for the first block row (`TypeT::Row`, `t` K-by-NK) or column
/// (`TypeT::Col`, `t` NK-by-K) of an s.p.d. block Toeplitz matrix, computes
/// the inverse generator and/or Cholesky factors as selected by `job`.
/// On exit `t` holds the Cholesky factor of its first block and the
/// Householder information. INFO = 1 (Computation) when T is not
/// numerically positive definite.
///
/// Purpose: Schur algorithm for block Toeplitz Cholesky factorization.
/// Rationale: The column form is run as the row form on transposed views, as MB02CX/MB02CY do.
/// Reference: Req: SSS-MB02CD, plans/20261218_173616_complete-slicot-port.md
pub fn mb02cd(job: Job, typet: TypeT, k: usize, n: usize, t: MatMut<'_, f64>) -> Result<Mb02cdOut> {
    let nk = n * k;
    let (tr, tc) = if typet == TypeT::Row { (k, nk) } else { (nk, k) };
    if t.nrows() != tr || t.ncols() != tc {
        return Err(Error::IllegalArgument("T"));
    }
    let mut out = if typet == TypeT::Row { row(job, k, n, t)? } else { row(job, k, n, t.transpose_mut())? };
    if typet == TypeT::Col {
        let tp = |m: Option<Mat<f64>>| m.map(|m| m.transpose().to_owned());
        out.g = tp(out.g);
        out.r = tp(out.r);
        out.l = tp(out.l);
    }
    Ok(out)
}

fn row(job: Job, k: usize, n: usize, mut t: MatMut<'_, f64>) -> Result<Mb02cdOut> {
    let compl = matches!(job, Job::L | Job::A);
    let compg = matches!(job, Job::G | Job::R) || compl;
    let compr = matches!(job, Job::R | Job::A | Job::O);
    let nk = n * k;
    let mut cs = vec![0.0; 3 * n.saturating_sub(1) * k];
    let mut g = compg.then(|| Mat::<f64>::zeros(2 * k, nk));
    let mut r = compr.then(|| Mat::<f64>::zeros(nk, nk));
    let mut l = compl.then(|| Mat::<f64>::zeros(nk, nk));
    if k == 0 || n == 0 {
        return Ok(Mb02cdOut { g, r, l, cs });
    }
    let notpd = || Error::Computation { info: 1, reason: "the Toeplitz matrix is not positive definite" };
    dpotrf(Uplo::Upper, t.as_mut().subcols_mut(0, k)).map_err(|_| notpd())?;
    if n > 1 {
        let (t1, t2) = t.as_mut().split_at_col_mut(k);
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, t1.as_ref(), t2);
    }
    if let Some(g) = g.as_mut() {
        dlaset(Part::Full, 0.0, 1.0, g.as_mut().submatrix_mut(k, 0, k, k));
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, t.as_ref().subcols(0, k), g.as_mut().submatrix_mut(k, 0, k, k));
        if n > 1 {
            dlacpy(Part::Upper, t.as_ref().subcols(0, nk - k), g.as_mut().submatrix_mut(k, k, k, nk - k));
        }
        let (mut top, bot) = g.as_mut().split_at_row_mut(k);
        dlacpy(Part::Lower, bot.as_ref().subcols(0, k), top.as_mut().subcols_mut(0, k));
        if let Some(l) = l.as_mut() {
            dlacpy(Part::Lower, bot.as_ref().subcols(0, k), l.as_mut().submatrix_mut(0, 0, k, k));
        }
    }
    if let Some(r) = r.as_mut() {
        dlacpy(Part::Upper, t.as_ref(), r.as_mut().subrows_mut(0, k));
    }
    if let Some(g) = g.as_mut() {
        for i in 2..=n {
            let sr = (i - 1) * k;
            let si = (n - i + 1) * k;
            let st = 3 * (i - 2) * k;
            let c = mb02cx(TypeT::Row, g.as_mut().submatrix_mut(k, k, k, k), t.as_mut().submatrix_mut(0, sr, k, k))
                .map_err(|_| notpd())?;
            cs[st..st + 3 * k].copy_from_slice(&c[..3 * k]);
            let csb = &cs[st..st + 3 * k];
            if n > i {
                let (tl, tr) = t.as_mut().split_at_col_mut(sr + k);
                mb02cy(
                    TypeT::Row,
                    Struct::None,
                    g.as_mut().submatrix_mut(k, 2 * k, k, (n - i) * k),
                    tr,
                    tl.as_ref().subcols(sr, k),
                    csb,
                )?;
            }
            if let Some(r) = r.as_mut() {
                let w = (n - i + 1) * k;
                dlacpy(Part::Upper, g.as_ref().submatrix(k, k, k, w), r.as_mut().submatrix_mut(sr, sr, k, w));
            }
            let h = t.as_ref().subcols(sr, k);
            dlaset(Part::Full, 0.0, 0.0, g.as_mut().submatrix_mut(k, si, k, k));
            let (mut top, mut bot) = g.as_mut().split_at_row_mut(k);
            mb02cy(TypeT::Row, Struct::Triangular, bot.as_mut().subcols_mut(0, k), top.as_mut().subcols_mut(sr, k), h, csb)?;
            mb02cy(
                TypeT::Row,
                Struct::None,
                bot.as_mut().subcols_mut(si, (i - 1) * k),
                top.as_mut().subcols_mut(0, (i - 1) * k),
                h,
                csb,
            )?;
            if let Some(l) = l.as_mut() {
                dlacpy(Part::Full, bot.as_ref().subcols(si, (i - 1) * k), l.as_mut().submatrix_mut(sr, 0, k, (i - 1) * k));
                dlacpy(Part::Lower, bot.as_ref().subcols(0, k), l.as_mut().submatrix_mut(sr, sr, k, k));
            }
        }
    } else if let Some(r) = r.as_mut() {
        if n > 1 {
            dlacpy(Part::Upper, t.as_ref().subcols(0, nk - k), r.as_mut().submatrix_mut(k, k, k, nk - k));
        }
        for i in 2..=n {
            let sr = (i - 1) * k;
            let st = 3 * (i - 2) * k;
            let c = mb02cx(TypeT::Row, r.as_mut().submatrix_mut(sr, sr, k, k), t.as_mut().submatrix_mut(0, sr, k, k))
                .map_err(|_| notpd())?;
            cs[st..st + 3 * k].copy_from_slice(&c[..3 * k]);
            if n > i {
                let w = (n - i) * k;
                let (tl, tr) = t.as_mut().split_at_col_mut(sr + k);
                mb02cy(TypeT::Row, Struct::None, r.as_mut().submatrix_mut(sr, sr + k, k, w), tr, tl.as_ref().subcols(sr, k), &cs[st..st + 3 * k])?;
                let (top, bot) = r.as_mut().split_at_row_mut(sr + k);
                dlacpy(Part::Upper, top.as_ref().submatrix(sr, sr, k, w), bot.submatrix_mut(0, sr + k, k, w));
            }
        }
    }
    Ok(Mb02cdOut { g, r, l, cs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn toeplitz_row() -> Mat<f64> {
        mat![[3.0, 1.0, 0.1, 0.1, 0.2, 0.05], [1.0, 4.0, 0.4, 0.1, 0.04, 0.2]]
    }

    fn full_t(t: &Mat<f64>, k: usize, n: usize) -> Mat<f64> {
        Mat::from_fn(n * k, n * k, |i, j| {
            let (bi, bj) = (i / k, j / k);
            if bj >= bi { t[(i % k, (bj - bi) * k + j % k)] } else { t[(j % k, (bi - bj) * k + i % k)] }
        })
    }

    #[test]
    fn row_factors_reproduce_t_and_inverse() {
        let t0 = toeplitz_row();
        let tf = full_t(&t0, 2, 3);
        let mut t = t0.clone();
        let o = mb02cd(Job::A, TypeT::Row, 2, 3, t.as_mut()).unwrap();
        let r = o.r.unwrap();
        let l = o.l.unwrap();
        let rr = r.transpose() * &r;
        let li = (l.transpose() * &l) * &tf;
        for i in 0..6 {
            for j in 0..6 {
                assert!((rr[(i, j)] - tf[(i, j)]).abs() < 1e-12);
                assert!((li[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
        let mut t2 = t0.clone();
        let o2 = mb02cd(Job::O, TypeT::Row, 2, 3, t2.as_mut()).unwrap();
        assert!((o2.r.unwrap() - &r).norm_max() < 1e-13);
    }

    #[test]
    fn column_is_transpose_of_row() {
        let t0 = toeplitz_row();
        let mut t = t0.clone();
        let o = mb02cd(Job::A, TypeT::Row, 2, 3, t.as_mut()).unwrap();
        let mut tc = t0.transpose().to_owned();
        let oc = mb02cd(Job::A, TypeT::Col, 2, 3, tc.as_mut()).unwrap();
        assert!((oc.r.unwrap().transpose() - o.r.unwrap()).norm_max() < 1e-13);
        assert!((oc.g.unwrap().transpose() - o.g.unwrap()).norm_max() < 1e-13);
        assert_eq!(oc.cs, o.cs);
    }

    #[test]
    fn not_positive_definite() {
        let mut t = mat![[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 2.0]];
        assert!(matches!(mb02cd(Job::G, TypeT::Row, 2, 2, t.as_mut()), Err(Error::Computation { info: 1, .. })));
    }
}
