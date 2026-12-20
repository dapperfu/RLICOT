//! MB02HD: Cholesky factor of T'T for a banded block Toeplitz matrix T (SSS-MB02HD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cu::{mb02cu, Typeg};
use super::mb02cv::{mb02cv, TypeG};
use super::mb02cy::Struct;
use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dorgqr::dorgqr;
use faer::linalg::matmul::matmul;
use faer::{Accum, Col, Mat, MatMut, MatRef, Par};

/// Generators kept between successive calls of [`mb02hd`] (the preserved
/// part of the Fortran DWORK). Start with `Default::default()` for P = 0 and
/// pass the same value to the following calls.
#[derive(Debug, Clone)]
pub struct Mb02hdState {
    /// Positive generator, LENR-by-L.
    p1: Mat<f64>,
    /// Second positive generator part, LENR-by-K.
    pd: Mat<f64>,
    /// Negative generator, LENR-by-(L+K).
    pn: Mat<f64>,
}

impl Default for Mb02hdState {
    fn default() -> Self {
        Self { p1: Mat::zeros(0, 0), pd: Mat::zeros(0, 0), pn: Mat::zeros(0, 0) }
    }
}

/// MB02HD: compute block columns `P+1 .. P+S` of the lower triangular `R`
/// (band storage) with `T'T = R R'`, for the banded K*M-by-L*N block
/// Toeplitz matrix `T` with block size (K, L), lower / upper block
/// bandwidths `ml` / `nu`.
///
/// * `triu`: `Struct::Triangular` when the last blocks of TC / TR are upper /
///   lower triangular.
/// * `tc`: (ML+1)K-by-L nonzero blocks of the first block column; `tr`:
///   K-by-NU*L blocks 2..NU+1 of the first block row. Both only read for P = 0.
/// * `rb`: on exit the band storage of the computed block columns; at least
///   `min(ML+NU+1, N)*L` (`None`) / `min((ML+NU)L+1, NL)` (`Triangular`)
///   rows and `min(S*L, min(MK, NL) - P*L)` columns.
/// * `state`: generators preserved between calls.
///
/// Fails with INFO = 1 when the first min(MK, NL) columns of T are not
/// (numerically) of full rank.
/// Purpose: Port of SLICOT MB02HD.
/// Rationale: The DWORK generators live in `state`; the set-up QR and the
/// MB02CU/MB02CV loop follow the Fortran.
/// Reference: Req: SSS-MB02HD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02hd(
    triu: Struct,
    k: usize,
    l: usize,
    m: usize,
    ml: usize,
    n: usize,
    nu: usize,
    p: usize,
    s: usize,
    tc: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
    mut rb: MatMut<'_, f64>,
    state: &mut Mb02hdState,
) -> Result<()> {
    let ltri = triu == Struct::Triangular;
    let x = (ml + nu + 1).min(n);
    let lenr = x * l;
    let sizr = if ltri { ((ml + nu) * l + 1).min(n * l) } else { lenr };
    let (mi, ni, li, ki, mli) = (m as i64, n as i64, l as i64, k as i64, ml as i64);
    let mk = m * k;
    let mn = mk.min(n * l);
    if m < 1 {
        return Err(Error::IllegalArgument("M"));
    }
    if ml >= m
        || (ml + 1) * k < l
        || (mk <= n * l
            && ((l > 0 && mli < mi - (mi * ki - 1).div_euclid(li.max(1)) - 1)
                || (l > 0 && mli < mi - (mi * ki) / li && (mk % l) < k)))
        || (mk >= n * l && mli * ki < ni * (li - ki))
    {
        return Err(Error::IllegalArgument("ML"));
    }
    if n < 1 {
        return Err(Error::IllegalArgument("N"));
    }
    if nu >= n || (ltri && (nu as i64) < 1 - mli) || (m + nu) * l < mn {
        return Err(Error::IllegalArgument("NU"));
    }
    if (p * l) as i64 - li >= mn as i64 {
        return Err(Error::IllegalArgument("P"));
    }
    if ((p + s) as i64 - 1) * li >= mn as i64 {
        return Err(Error::IllegalArgument("S"));
    }
    if p == 0 && (tc.nrows() < (ml + 1) * k || tc.ncols() < l) {
        return Err(Error::IllegalArgument("TC"));
    }
    if p == 0 && (tr.nrows() < k || tr.ncols() < nu * l) {
        return Err(Error::IllegalArgument("TR"));
    }
    if l * k * s == 0 {
        return Ok(());
    }
    let rbcols = (s * l).min(mn - p * l);
    if rb.nrows() < sizr.max(1) || rb.ncols() < rbcols {
        return Err(Error::IllegalArgument("RB"));
    }
    if p > 0 && (state.p1.nrows() != lenr || state.p1.ncols() != l || state.pd.ncols() != k) {
        return Err(Error::IllegalArgument("STATE"));
    }
    let fail = Error::Computation { info: 1, reason: "the full rank condition for T is (numerically) violated" };
    let mut posr = 0;
    let (pre, stps);
    if p == 0 {
        let lenc = (ml + 1) * k;
        /* Purpose: LENL = MAX(ML + 1 + MIN(NU, N - M), 0) as MB02HD.f line 311, in signed arithmetic.
         * Rationale: N - M is negative when N < M; clamping it to 0 gave one LENL too many, so an
         * extra TC block was written into the circular generator and wrapped onto its first rows.
         * Reference: plans/20261219_211924_check-known-mismatches.md */
        let lenl = (mli + 1 + (nu as i64).min(ni - mi)).max(0) as usize;
        let mut q = tc.submatrix(0, 0, lenc, l).to_owned();
        let tau = dgeqrf(q.as_mut());
        let mut p1 = Mat::<f64>::zeros(lenr, l);
        for j in 0..l {
            for i in 0..=j {
                p1[(j, i)] = q[(i, j)];
            }
        }
        dorgqr(q.as_mut(), Col::from_fn(tau.len(), |i| tau[i]).as_ref());
        // Blocks TC(ML-1-j) of the first block column, stored side by side.
        let w2 = Mat::<f64>::from_fn(k, ml * l, |r, c| tc[((ml - 1 - c / l) * k + r, c % l)]);
        let mut len = nu * l;
        for i in 1..=ml + 1 {
            let qb = q.as_ref().subrows((i - 1) * k, k);
            let mm = (i - 1).min(n - 1) * l;
            if mm > 0 {
                let a = w2.as_ref().subcols((ml + 1 - i) * l, mm);
                matmul(p1.as_mut().subrows_mut(l, mm), Accum::Add, a.transpose(), qb, 1.0, Par::Seq);
            }
            if len > 0 {
                let a = tr.subcols(0, len);
                let dst = p1.as_mut().subrows_mut(l + (i - 1) * l, len);
                matmul(dst, Accum::Add, a.transpose(), qb, 1.0, Par::Seq);
            }
            if i + nu >= n {
                len = len.saturating_sub(l);
            }
        }
        for i in 1..=l {
            let c = if ltri { sizr.min(n * l - i + 1) } else { lenr - i + 1 };
            for r in 0..c {
                rb[(r, posr)] = p1[(i - 1 + r, i - 1)];
            }
            if !ltri && lenr < n * l && i > 1 {
                for r in 0..i - 1 {
                    rb[(lenr - i + 1 + r, posr)] = 0.0;
                }
            }
            posr += 1;
        }
        if n == 1 {
            return Ok(());
        }
        let mut pd = Mat::<f64>::zeros(lenr, k);
        pd.as_mut().subrows_mut(0, nu * l).copy_from(tr.subcols(0, nu * l).transpose());
        let mut pn = Mat::<f64>::zeros(lenr, l + k);
        pn.as_mut().submatrix_mut(0, 0, lenr - l, l).copy_from(p1.as_ref().subrows(l, lenr - l));
        let mut r0 = ((m - ml - 1) * l) % lenr;
        let mut pt = ml * k;
        for _ in 0..(ml + 1).min(lenl) {
            pn.as_mut().submatrix_mut(r0, l, l, k).copy_from(tc.submatrix(pt, 0, k, l).transpose());
            pt = pt.wrapping_sub(k);
            r0 = (r0 + l) % lenr;
        }
        let mut pt = 0;
        for _ in ml + 2..=lenl {
            pn.as_mut().submatrix_mut(r0, l, l, k).copy_from(tr.submatrix(0, pt, k, l).transpose());
            pt += l;
            r0 = (r0 + l) % lenr;
        }
        *state = Mb02hdState { p1, pd, pn };
        pre = 1;
        stps = s - 1;
    } else {
        pre = p;
        stps = s;
    }
    let Mb02hdState { p1, pd, pn } = state;
    let mut head = ((pre - 1) * l) % lenr;
    for i in pre..pre + stps {
        let col2 = if (i as i64) < mi - mli { l } else { k + l };
        let kk = l.min(mk - i * l);
        let out = mb02cu(
            Typeg::Column,
            0,
            p1.as_mut().submatrix_mut(0, 0, kk, kk),
            pd.as_mut().submatrix_mut(head, 0, kk, k),
            pn.as_mut().submatrix_mut(head, 0, kk, col2),
            0.0,
        )
        .map_err(|_| fail.clone())?;
        let rem = (n - i) as i64 * li;
        let kki = kk as i64;
        let len = (rem - kki).min(lenr as i64 - head as i64 - kki).max(0) as usize;
        let len2 = (rem - len as i64 - kki).min(head as i64).max(0) as usize;
        /* MB02CV quick-returns on N = 0 in Fortran; the Rust port rejects N < K for 'T'. */
        let st1 = if len == lenr - kk && len > 0 { triu } else { Struct::None };
        let st2 = if rem >= lenr as i64 && len2 > 0 { triu } else { Struct::None };
        let a2 = pd.as_ref().submatrix(head, 0, kk, k).to_owned();
        let b = pn.as_ref().submatrix(head, 0, kk, col2).to_owned();
        let a1 = Mat::<f64>::zeros(kk, kk);
        mb02cv(
            TypeG::Col,
            st1,
            0,
            0,
            a1.as_ref(),
            a2.as_ref(),
            b.as_ref(),
            p1.as_mut().submatrix_mut(kk, 0, len, kk),
            pd.as_mut().submatrix_mut(head + kk, 0, len, k),
            pn.as_mut().submatrix_mut(head + kk, 0, len, col2),
            &out.cs,
        )?;
        mb02cv(
            TypeG::Col,
            st2,
            0,
            0,
            a1.as_ref(),
            a2.as_ref(),
            b.as_ref(),
            p1.as_mut().submatrix_mut(kk + len, 0, len2, kk),
            pd.as_mut().submatrix_mut(0, 0, len2, k),
            pn.as_mut().submatrix_mut(0, 0, len2, col2),
            &out.cs,
        )?;
        pd.as_mut().submatrix_mut(head, 0, l, k).fill(0.0);
        pn.as_mut().submatrix_mut(head, 0, l, col2).fill(0.0);
        let remu = (n - i) * l;
        for j in 1..=kk {
            let c = if ltri { sizr.min(remu - j + 1) } else { (sizr - j + 1).min(remu - j + 1) };
            for r in 0..c {
                rb[(r, posr)] = p1[(j - 1 + r, j - 1)];
            }
            if !ltri && lenr < remu {
                for r in 0..j - 1 {
                    rb[(c + r, posr)] = 0.0;
                }
            }
            posr += 1;
        }
        head = (head + l) % lenr;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn example() -> (Mat<f64>, Mat<f64>) {
        let tc = mat![[4.0, 4.0], [1.0, 3.0], [2.0, 1.0], [2.0, 2.0], [4.0, 4.0], [3.0, 4.0]];
        let tr = mat![[1.0, 3.0], [2.0, 1.0]];
        (tc, tr)
    }

    /// Full block Toeplitz T (K*M-by-L*N) from TC and TR.
    fn full(tc: &Mat<f64>, tr: &Mat<f64>, k: usize, l: usize, m: usize, n: usize) -> Mat<f64> {
        let (ml, nu) = (tc.nrows() / k - 1, tr.ncols() / l);
        Mat::from_fn(m * k, n * l, |i, j| {
            let (bi, bj) = (i / k, j / l);
            if bi >= bj && bi - bj <= ml {
                tc[((bi - bj) * k + i % k, j % l)]
            } else if bj > bi && bj - bi <= nu {
                tr[(i % k, (bj - bi - 1) * l + j % l)]
            } else {
                0.0
            }
        })
    }

    #[test]
    fn reconstructs_tt_and_incremental() {
        let (k, l, m, ml, n, nu) = (2, 2, 6, 2, 5, 1);
        let (tc, tr) = example();
        let t = full(&tc, &tr, k, l, m, n);
        let tt = t.transpose() * &t;
        let lenr = 8;
        let mut rb = Mat::<f64>::zeros(lenr, 10);
        let mut st = Mb02hdState::default();
        mb02hd(Struct::None, k, l, m, ml, n, nu, 0, 2, tc.as_ref(), tr.as_ref(), rb.as_mut().subcols_mut(0, 4), &mut st)
            .unwrap();
        let e = Mat::<f64>::zeros(0, 0);
        mb02hd(Struct::None, k, l, m, ml, n, nu, 2, 3, e.as_ref(), e.as_ref(), rb.as_mut().subcols_mut(4, 6), &mut st)
            .unwrap();
        let r = Mat::from_fn(10, 10, |i, j| if i >= j && i - j < lenr { rb[(i - j, j)] } else { 0.0 });
        let rrt = &r * r.transpose();
        for i in 0..10 {
            for j in 0..10 {
                assert!((rrt[(i, j)] - tt[(i, j)]).abs() < 1e-10, "({i},{j})");
            }
        }
    }

    #[test]
    fn illegal_ml() {
        let (tc, tr) = example();
        let mut rb = Mat::<f64>::zeros(8, 10);
        let mut st = Mb02hdState::default();
        let r = mb02hd(Struct::None, 2, 2, 6, 6, 5, 1, 0, 5, tc.as_ref(), tr.as_ref(), rb.as_mut(), &mut st);
        assert!(matches!(r, Err(Error::IllegalArgument("ML"))));
    }
}
