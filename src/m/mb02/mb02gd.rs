//! MB02GD: Cholesky factor of a banded s.p.d. block Toeplitz matrix (SSS-MB02GD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cu::{mb02cu, Typeg};
use super::mb02cv::{mb02cv, TypeG};
pub use super::mb02cx::TypeT;
use super::mb02cy::Struct;
use crate::error::{Error, Result};
use crate::la::dpotrf::dpotrf;
use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Negative generator kept between successive calls of [`mb02gd`]
/// (the preserved part of the Fortran DWORK). Start with `Default::default()`
/// for P = 0 and pass the same value to the following calls.
#[derive(Debug, Clone)]
pub struct Mb02gdState {
    w: Mat<f64>,
}

impl Default for Mb02gdState {
    fn default() -> Self {
        Self { w: Mat::zeros(0, 0) }
    }
}

/// MB02GD: compute block rows / columns `P+1 .. P+S` of the Cholesky factor
/// of a banded s.p.d. block Toeplitz matrix with block size `k`, `n` blocks
/// and lower block bandwidth `nl`.
///
/// * `typet`: `Row` (T holds the first block row, upper factor) or `Col`
///   (first block column, lower factor).
/// * `t`: K-by-(NL+1)K (`Row`) or (NL+1)K-by-K (`Column`). For P = 0 the
///   first block row / column of the Toeplitz matrix, otherwise the P-th
///   block row / column of the factor; on exit the (P+S)-th one.
/// * `rb`: band storage of the factor (see the Fortran documentation), at
///   least `SIZR` rows (`(NL+1)K`, or `NL*K+1` for `Struct::Triangular`) and
///   `min(NL+S, N-P)*K` (`Row`) / `min(S, N-P)*K` (`Column`) columns. For
///   `Row`, `P > 0`, it must hold the previous call's trailing columns.
/// * `state`: generator preserved between calls.
///
/// Fails with INFO = 1 when the matrix is not (numerically) positive definite.
/// Purpose: Port of SLICOT MB02GD.
/// Rationale: The DWORK generator lives in `state`; the loop calls MB02CU/MB02CV as Fortran does.
/// Reference: Req: SSS-MB02GD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02gd(
    typet: TypeT,
    triu: Struct,
    k: usize,
    n: usize,
    nl: usize,
    p: usize,
    s: usize,
    mut t: MatMut<'_, f64>,
    mut rb: MatMut<'_, f64>,
    state: &mut Mb02gdState,
) -> Result<()> {
    let ltri = triu == Struct::Triangular;
    let isrow = typet == TypeT::Row;
    let lenr = (nl + 1) * k;
    let sizr = if ltri { nl * k + 1 } else { lenr };
    if (ltri && n < 2) || n < 1 {
        return Err(Error::IllegalArgument("N"));
    }
    if nl >= n || (ltri && nl < 1) {
        return Err(Error::IllegalArgument("NL"));
    }
    if p > n {
        return Err(Error::IllegalArgument("P"));
    }
    if s > n - p {
        return Err(Error::IllegalArgument("S"));
    }
    let (tr, tc) = if isrow { (k, lenr) } else { (lenr, k) };
    if t.nrows() < tr || t.ncols() < tc {
        return Err(Error::IllegalArgument("T"));
    }
    let rbcols = if isrow { (nl + s).min(n - p) * k } else { s.min(n - p) * k };
    if s * k > 0 && (rb.nrows() < sizr.max(1) || rb.ncols() < rbcols) {
        return Err(Error::IllegalArgument("RB"));
    }
    if s * k == 0 {
        return Ok(());
    }
    let wdims = if isrow { (k, lenr) } else { (lenr, k) };
    if p > 0 && (state.w.nrows(), state.w.ncols()) != wdims {
        return Err(Error::IllegalArgument("STATE"));
    }
    let fail = Error::Computation { info: 1, reason: "the Toeplitz matrix is not (numerically) positive definite" };
    let (pre, stps);
    let mut posr; // 0-based column of RB
    if p == 0 {
        if isrow {
            dpotrf(Uplo::Upper, t.as_mut().submatrix_mut(0, 0, k, k)).map_err(|_| fail.clone())?;
            if nl > 0 {
                let (a, b) = t.as_mut().subcols_mut(0, lenr).split_at_col_mut(k);
                dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, a.as_ref(), b);
            }
            let last = if ltri { lenr - k } else { lenr };
            for i in 1..=last {
                let m = i.min(k);
                let r0 = (sizr as i64 - i as i64).max(0) as usize;
                for r in 0..m {
                    rb[(r0 + r, i - 1)] = t[(r, i - 1)];
                }
            }
            if ltri {
                for i in (1..=k).rev() {
                    for r in 0..i {
                        rb[(r, lenr - i)] = t[(k - i + r, lenr - i)];
                    }
                }
            }
            if n == 1 {
                return Ok(());
            }
            let mut w = Mat::<f64>::zeros(k, lenr);
            w.as_mut().subcols_mut(0, nl * k).copy_from(t.as_ref().subcols(k, nl * k));
            state.w = w;
            posr = k;
        } else {
            dpotrf(Uplo::Lower, t.as_mut().submatrix_mut(0, 0, k, k)).map_err(|_| fail.clone())?;
            if nl > 0 {
                let (a, b) = t.as_mut().subrows_mut(0, lenr).split_at_row_mut(k);
                dtrsm(Side::Right, Uplo::Lower, Trans::Yes, Diag::NonUnit, 1.0, a.as_ref(), b);
            }
            for i in 1..=k {
                let len = if ltri { sizr } else { lenr - i + 1 };
                for r in 0..len {
                    rb[(r, i - 1)] = t[(i - 1 + r, i - 1)];
                }
                if !ltri && lenr < n * k && i > 1 {
                    for r in 0..i - 1 {
                        rb[(lenr - i + 1 + r, i - 1)] = 0.0;
                    }
                }
            }
            posr = k;
            if n == 1 {
                return Ok(());
            }
            let mut w = Mat::<f64>::zeros(lenr, k);
            w.as_mut().subrows_mut(0, nl * k).copy_from(t.as_ref().subrows(k, nl * k));
            state.w = w;
        }
        pre = 1;
        stps = s - 1;
    } else {
        pre = p;
        stps = s;
        posr = 0;
    }
    let mut head = ((pre - 1) * k) % lenr;
    let w = &mut state.w;
    let empty = Mat::<f64>::zeros(0, 0);
    for i in pre..pre + stps {
        let rem = (n - i) as i64 * k as i64;
        let len = (rem - k as i64).min(lenr as i64 - head as i64 - k as i64).max(0) as usize;
        let len2 = (rem - len as i64 - k as i64).min(head as i64).max(0) as usize;
        // MB02CV quick-returns on N = 0 in Fortran; the Rust port rejects N < K for 'T'.
        let st1 = if len == lenr - k && len > 0 { triu } else { Struct::None };
        let st2 = if rem >= lenr as i64 && len2 > 0 { triu } else { Struct::None };
        if isrow {
            let out = mb02cu(
                Typeg::Row,
                0,
                t.as_mut().submatrix_mut(0, 0, k, k),
                Mat::<f64>::zeros(0, k).as_mut(),
                w.as_mut().submatrix_mut(0, head, k, k),
                0.0,
            )
            .map_err(|_| fail.clone())?;
            let b = w.as_ref().submatrix(0, head, k, k).to_owned();
            let a2 = Mat::<f64>::zeros(0, k);
            mb02cv(
                TypeG::Row,
                st1,
                0,
                0,
                empty.as_ref(),
                a2.as_ref(),
                b.as_ref(),
                t.as_mut().submatrix_mut(0, k, k, len),
                Mat::<f64>::zeros(0, len).as_mut(),
                w.as_mut().submatrix_mut(0, head + k, k, len),
                &out.cs,
            )?;
            mb02cv(
                TypeG::Row,
                st2,
                0,
                0,
                empty.as_ref(),
                a2.as_ref(),
                b.as_ref(),
                t.as_mut().submatrix_mut(0, k + len, k, len2),
                Mat::<f64>::zeros(0, len2).as_mut(),
                w.as_mut().submatrix_mut(0, 0, k, len2),
                &out.cs,
            )?;
            w.as_mut().submatrix_mut(0, head, k, k).fill(0.0);
            let tot = len + len2 + k;
            let last = if ltri { tot.min(lenr - k) } else { tot };
            for j in 1..=last {
                let r0 = (sizr as i64 - j as i64).max(0) as usize;
                for r in 0..j.min(k) {
                    rb[(r0 + r, posr + j - 1)] = t[(r, j - 1)];
                }
                if !ltri && j > lenr - k {
                    for r in 0..sizr - j {
                        rb[(r, posr + j - 1)] = 0.0;
                    }
                }
            }
            if ltri && tot >= lenr {
                for jj in (1..=k).rev() {
                    for r in 0..jj {
                        rb[(r, posr + lenr - jj)] = t[(k - jj + r, lenr - jj)];
                    }
                }
            }
        } else {
            let out = mb02cu(
                Typeg::Column,
                0,
                t.as_mut().submatrix_mut(0, 0, k, k),
                Mat::<f64>::zeros(k, 0).as_mut(),
                w.as_mut().submatrix_mut(head, 0, k, k),
                0.0,
            )
            .map_err(|_| fail.clone())?;
            let b = w.as_ref().submatrix(head, 0, k, k).to_owned();
            let a2 = Mat::<f64>::zeros(k, 0);
            mb02cv(
                TypeG::Col,
                st1,
                0,
                0,
                empty.as_ref(),
                a2.as_ref(),
                b.as_ref(),
                t.as_mut().submatrix_mut(k, 0, len, k),
                Mat::<f64>::zeros(len, 0).as_mut(),
                w.as_mut().submatrix_mut(head + k, 0, len, k),
                &out.cs,
            )?;
            mb02cv(
                TypeG::Col,
                st2,
                0,
                0,
                empty.as_ref(),
                a2.as_ref(),
                b.as_ref(),
                t.as_mut().submatrix_mut(k + len, 0, len2, k),
                Mat::<f64>::zeros(len2, 0).as_mut(),
                w.as_mut().submatrix_mut(0, 0, len2, k),
                &out.cs,
            )?;
            w.as_mut().submatrix_mut(head, 0, k, k).fill(0.0);
            let remu = (n - i) * k;
            for j in 1..=k {
                let c = if ltri { sizr.min(remu - j + 1) } else { (sizr - j + 1).min(remu - j + 1) };
                for r in 0..c {
                    rb[(r, posr)] = t[(j - 1 + r, j - 1)];
                }
                if !ltri && lenr < remu {
                    for r in 0..j - 1 {
                        rb[(c + r, posr)] = 0.0;
                    }
                }
                posr += 1;
            }
        }
        if isrow {
            posr += k;
        }
        head = (head + k) % lenr;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Full s.p.d. block Toeplitz matrix from its first block row (K-by-(NL+1)K).
    fn full(tr: &Mat<f64>, k: usize, n: usize) -> Mat<f64> {
        let nl = tr.ncols() / k - 1;
        Mat::from_fn(n * k, n * k, |i, j| {
            let (bi, bj) = (i / k, j / k);
            if bi == bj {
                let (r, c) = ((i % k).min(j % k), (i % k).max(j % k));
                tr[(r, c)]
            } else if bj > bi && bj - bi <= nl {
                tr[(i % k, (bj - bi) * k + j % k)]
            } else if bi > bj && bi - bj <= nl {
                tr[(j % k, (bi - bj) * k + i % k)]
            } else {
                0.0
            }
        })
    }

    fn data() -> Mat<f64> {
        mat![[3.0, 1.0, 0.1, 0.4, 0.2, 0.0], [0.0, 4.0, 0.1, 0.1, 0.05, 0.2]]
    }

    /// Upper factor from row band storage: R(i, j) = RB(sizr-1 + i - j, j).
    fn check_row(rb: &Mat<f64>, sizr: usize, a: &Mat<f64>) {
        let nk = a.nrows();
        let r = Mat::from_fn(nk, nk, |i, j| {
            if j >= i && j - i < sizr { rb[(sizr - 1 + i - j, j)] } else { 0.0 }
        });
        let rtr = r.transpose() * &r;
        for i in 0..nk {
            for j in 0..nk {
                assert!((rtr[(i, j)] - a[(i, j)]).abs() < 1e-12, "({i},{j})");
            }
        }
    }

    #[test]
    fn row_full_band_reconstructs() {
        let (k, n, nl) = (2, 4, 2);
        let t0 = data();
        let a = full(&t0, k, n);
        let mut t = t0.clone();
        let mut rb = Mat::<f64>::zeros(6, 8);
        let mut st = Mb02gdState::default();
        mb02gd(TypeT::Row, Struct::None, k, n, nl, 0, n, t.as_mut(), rb.as_mut(), &mut st).unwrap();
        check_row(&rb, 6, &a);
    }

    #[test]
    fn column_matches_row_and_incremental() {
        let (k, n, nl) = (2, 4, 2);
        let t0 = data();
        let mut tr = t0.clone();
        let mut rbr = Mat::<f64>::zeros(6, 8);
        let mut st = Mb02gdState::default();
        mb02gd(TypeT::Row, Struct::None, k, n, nl, 0, n, tr.as_mut(), rbr.as_mut(), &mut st).unwrap();
        // Column form, computed in two calls.
        let mut tc = t0.transpose().to_owned();
        let mut rb1 = Mat::<f64>::zeros(6, 2);
        let mut st = Mb02gdState::default();
        mb02gd(TypeT::Col, Struct::None, k, n, nl, 0, 1, tc.as_mut(), rb1.as_mut(), &mut st).unwrap();
        let mut rb2 = Mat::<f64>::zeros(6, 6);
        mb02gd(TypeT::Col, Struct::None, k, n, nl, 1, 3, tc.as_mut(), rb2.as_mut(), &mut st).unwrap();
        // Lower L = R^T: column j of L in band = L(j.., j); compare with R(j, j..).
        for j in 0..8 {
            let col = |r: usize| if j < 2 { rb1[(r, j)] } else { rb2[(r, j - 2)] };
            for d in 0..6.min(8 - j) {
                let upper = rbr[(5 - d, j + d)];
                assert!((col(d) - upper).abs() < 1e-12, "j={j} d={d}");
            }
        }
    }

    #[test]
    fn not_positive_definite() {
        let mut t = mat![[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 2.0]];
        let mut rb = Mat::<f64>::zeros(4, 6);
        let mut st = Mb02gdState::default();
        let r = mb02gd(TypeT::Row, Struct::None, 2, 3, 1, 0, 3, t.as_mut(), rb.as_mut(), &mut st);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
    }

    #[test]
    fn illegal_nl() {
        let mut t = data();
        let mut rb = Mat::<f64>::zeros(6, 8);
        let mut st = Mb02gdState::default();
        let r = mb02gd(TypeT::Row, Struct::Triangular, 2, 4, 0, 0, 4, t.as_mut(), rb.as_mut(), &mut st);
        assert!(matches!(r, Err(Error::IllegalArgument("NL"))));
    }
}
