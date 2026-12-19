//! IB01PY: structured QR factor of Q, applied to Kexpand, and estimation of
//! B and D (SSS-IB01PY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::Meth;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::Norm;
use crate::la::dormqr::dormqr;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsm::dtrsm;
use crate::la::dtrtrs::dtrtrs;
use crate::m::mb02::mb02qy;
use crate::m::mb03::{mb03od, JobQr};
use crate::m::mb04::mb04od;
use crate::m::mb04::mb04oy;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Mode JOB of IB01PY.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01pyJob {
    /// 'N': only the R factor of Q and the transformed Kexpand.
    N,
    /// 'B': compute B.
    B,
    /// 'D': compute B and D.
    D,
}

/// Results of [`ib01py`].
#[derive(Debug, Clone)]
pub struct Ib01pyOut {
    /// `L*NOBR` square: R factor of Q (or its complete orthogonal
    /// factorization details when Q is rank deficient).
    pub r: Mat<f64>,
    /// `L*NOBR`-by-M matrix H (see the SLICOT documentation).
    pub h: Mat<f64>,
    /// B (N-by-M) when M > 0 and JOB is B or D.
    pub b: Option<Mat<f64>>,
    /// D (L-by-M) when M > 0 and JOB is D.
    pub d: Option<Mat<f64>>,
    /// Reciprocal condition number of R when B is computed.
    pub rcond: Option<f64>,
    /// 4 when the least squares problem is rank deficient, else 0.
    pub iwarn: i32,
}

/// IB01PY: `ul` is `L*NOBR` square (MOESP, Un; first N columns not
/// referenced) or `(N+L)`-by-`L*NOBR` (N4SID, matrix L); on exit its leading
/// part holds F. `k` is `p/s`-by-`M*NOBR` (transformed on exit). `r1`
/// (`L*(NOBR-1)`-by-N) and `tau1` are used only for MOESP with B wanted and
/// `rankr1 == n`; `pgal` (N-by-`L*(NOBR-1)`) only for N4SID or MOESP with
/// `rankr1 < n`. Unused inputs are not referenced and may be empty.
/// `tol <= 0` selects `(L*NOBR)^2*EPS`.
///
/// Purpose: Fast B and D estimation step of subspace identification.
/// Rationale: Overlapping in-place Fortran block operations are done through owned block copies.
/// Reference: Req: SSS-IB01PY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01py(
    meth: Meth,
    job: Ib01pyJob,
    nobr: usize,
    n: usize,
    m: usize,
    l: usize,
    rankr1: usize,
    mut ul: MatMut<'_, f64>,
    r1: MatRef<'_, f64>,
    tau1: &[f64],
    pgal: MatRef<'_, f64>,
    mut k: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ib01pyOut> {
    let moesp = meth == Meth::Moesp;
    let withd = job == Ib01pyJob::D;
    let withb = withd || job == Ib01pyJob::B;
    let mnobr = m * nobr;
    let lnobr = l * nobr;
    let ldun2 = lnobr.saturating_sub(l);
    if nobr <= 1 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    if n >= nobr || n == 0 {
        return Err(Error::IllegalArgument("N"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    let nrow = if moesp { lnobr - n } else { n + l };
    let nrowml = nrow - l;
    let useb = m > 0 && withb;
    if moesp && useb && rankr1 > n {
        return Err(Error::IllegalArgument("RANKR1"));
    }
    if ul.nrows() < if moesp { lnobr } else { nrow } || ul.ncols() < lnobr {
        return Err(Error::IllegalArgument("UL"));
    }
    let use_r1 = useb && moesp && rankr1 == n;
    if use_r1 && (r1.nrows() < ldun2 || r1.ncols() < n || tau1.len() < n) {
        return Err(Error::IllegalArgument("R1"));
    }
    let use_pgal = (!moesp) || (useb && rankr1 < n);
    if use_pgal && (pgal.nrows() < n || pgal.ncols() < ldun2) {
        return Err(Error::IllegalArgument("PGAL"));
    }
    if k.nrows() < nrow || k.ncols() < mnobr {
        return Err(Error::IllegalArgument("K"));
    }

    let mut r = Mat::<f64>::zeros(lnobr, lnobr);
    if moesp {
        for i in 1..=nobr {
            for c in 0..l {
                for q in 0..nrow {
                    r[(q, l * (nobr - i) + c)] = ul[(l * (i - 1) + c, n + q)];
                }
            }
        }
    } else {
        // 1-based counters as in the Fortran.
        let mut jl = lnobr;
        let mut jm = ldun2;
        let mut ji = 1;
        while ji <= ldun2 {
            for j in (ji..=ji + l - 1).rev() {
                for i in 0..n {
                    r[(i, j - 1)] = pgal[(i, jm - 1)] - ul[(i, jl - 1)];
                }
                for i in n..nrow {
                    r[(i, j - 1)] = -ul[(i, jl - 1)];
                }
                jl -= 1;
                jm -= 1;
            }
            ji += l;
        }
        for j in (ldun2 + 1..=lnobr).rev() {
            for i in 0..nrow {
                r[(i, j - 1)] = -ul[(i, jl - 1)];
            }
            jl -= 1;
            r[(n + j - ldun2 - 1, j - 1)] += 1.0;
        }
    }
    let tau = dgeqrf(r.as_mut().submatrix_mut(0, 0, nrow, l));
    {
        let (a, c) = r.as_mut().split_at_col_mut(l);
        dormqr(Side::Left, Trans::Yes, a.as_ref().subrows(0, nrow), &tau, c.subrows_mut(0, nrow));
    }
    dormqr(Side::Left, Trans::Yes, r.as_ref().submatrix(0, 0, nrow, l), &tau, k.as_mut().submatrix_mut(0, 0, nrow, mnobr));
    ul.as_mut().submatrix_mut(0, 0, nrowml, ldun2).copy_from(r.as_ref().submatrix(l, l, nrowml, ldun2));
    let mut h = Mat::<f64>::zeros(lnobr, m);
    h.as_mut().submatrix_mut(0, 0, l, m).copy_from(k.as_ref().submatrix(0, 0, l, m));
    for i in 1..nobr {
        let w = lnobr - l * i;
        for c in 0..w {
            for q in 0..=c.min(l - 1) {
                r[(l * i + q, l * i + c)] = r[(l * (i - 1) + q, l * (i - 1) + c)];
            }
        }
        let mm = lnobr - l * (i + 1);
        let mut rr = r.as_ref().submatrix(l * i, l * i, l, l).to_owned();
        let mut bb = r.as_ref().submatrix(l * i, l * (i + 1), l, mm).to_owned();
        let tau = {
            let (a, c) = ul.as_mut().submatrix_mut(0, l * (i - 1), nrowml, l + mm).split_at_col_mut(l);
            let mut aa = a;
            mb04od(Uplo::Lower, rr.as_mut(), aa.as_mut(), bb.as_mut(), c)?
        };
        r.as_mut().submatrix_mut(l * i, l * i, l, l).copy_from(&rr);
        r.as_mut().submatrix_mut(l * i, l * (i + 1), l, mm).copy_from(&bb);
        let len = m * (nobr - i);
        for j in 0..l {
            let v = ul.as_ref().col(l * (i - 1) + j).subrows(0, nrowml).to_owned();
            let (top, bot) = k.as_mut().split_at_row_mut(l);
            let row = top.row_mut(j).subcols_mut(m * i, len);
            let b = bot.submatrix_mut(0, 0, nrowml, len);
            mb04oy(v.as_ref(), tau[j], row, b)?;
        }
        h.as_mut().submatrix_mut(l * i, 0, l, m).copy_from(k.as_ref().submatrix(0, m * i, l, m));
    }
    if !useb {
        return Ok(Ib01pyOut { r, h, b: None, d: None, rcond: None, iwarn: 0 });
    }

    let eps = dlamch(Mach::Precision);
    let thresh = eps.powf(2.0 / 3.0);
    let toll = if tol <= 0.0 { (lnobr * lnobr) as f64 * eps } else { tol };
    let mut iwarn = 0;
    let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, r.as_ref());
    if rcond > toll.max(thresh) {
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, r.as_ref(), h.as_mut());
    } else {
        for j in 0..lnobr {
            for i in j + 1..lnobr {
                r[(i, j)] = 0.0;
            }
        }
        let res = mb03od(JobQr::Factor, r.as_mut(), &vec![false; lnobr], toll, 0.0)?;
        dormqr(Side::Left, Trans::Yes, r.as_ref(), &res.tau, h.as_mut());
        if res.rank < lnobr {
            iwarn = 4;
        }
        mb02qy(res.rank, r.as_mut(), &res.jpvt, h.as_mut())?;
    }
    let d = withd.then(|| h.as_ref().submatrix(ldun2, 0, l, m).to_owned());
    let nobrh = nobr / 2 + nobr % 2 - 1;
    for j in 0..m {
        for i in 0..nobrh {
            for q in 0..l {
                let (a, b) = (l * i + q, l * (nobr - i - 2) + q);
                let t = h[(a, j)];
                h[(a, j)] = h[(b, j)];
                h[(b, j)] = t;
            }
        }
    }
    let b = if use_r1 {
        dormqr(Side::Left, Trans::Yes, r1.submatrix(0, 0, ldun2, n), &tau1[..n], h.as_mut().subrows_mut(0, ldun2));
        let mut b = h.as_ref().submatrix(0, 0, n, m).to_owned();
        dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, r1.submatrix(0, 0, n, n), b.as_mut()).map_err(|e| match e {
            Error::Computation { .. } => Error::Computation { info: 3, reason: "a singular upper triangular matrix was found" },
            e => e,
        })?;
        b
    } else {
        pgal.submatrix(0, 0, n, ldun2) * h.as_ref().subrows(0, ldun2)
    };
    Ok(Ib01pyOut { r, h, b: Some(b), d, rcond: Some(rcond), iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(i: usize, j: usize) -> f64 {
        ((i * 7 + j * 11 + 5) % 13) as f64 / 6.0 - 1.0
    }

    /// Q from its blocks, for checking the R factor: R'R == Q'Q.
    #[test]
    fn moesp_r_factor_and_b() {
        let (nobr, n, m, l) = (4, 2, 1, 2);
        let lnobr = l * nobr;
        let nrow = lnobr - n;
        let ul0 = Mat::from_fn(lnobr, lnobr, f);
        let k0 = Mat::from_fn(nrow, m * nobr, |i, j| f(j + 3, i + 1));
        // Build Q explicitly: block (bi, bj) is Q_1,(s - bj + bi) for bj >= bi.
        let p = nobr * nrow;
        let mut q = Mat::<f64>::zeros(p, lnobr);
        for bi in 0..nobr {
            for bj in bi..nobr {
                let idx = nobr - (bj - bi); // Q_1,idx, 1-based
                for c in 0..l {
                    for rr in 0..nrow {
                        q[(bi * nrow + rr, bj * l + c)] = ul0[(l * (idx - 1) + c, n + rr)];
                    }
                }
            }
        }
        let pgal = Mat::from_fn(n, lnobr - l, |i, j| f(i + 2, j));
        let (mut ul, mut k) = (ul0.clone(), k0.clone());
        let out = ib01py(
            Meth::Moesp, Ib01pyJob::D, nobr, n, m, l, 0, ul.as_mut(), Mat::<f64>::zeros(0, 0).as_ref(), &[],
            pgal.as_ref(), k.as_mut(), 0.0,
        )
        .unwrap();
        let ru = Mat::from_fn(lnobr, lnobr, |i, j| if i <= j { out.r[(i, j)] } else { 0.0 });
        assert_eq!(out.iwarn, 0);
        {
            let e: Mat<f64> = ru.transpose() * &ru - q.transpose() * &q;
            assert!(e.norm_max() < 1e-10);
            // X solves Q'Q X = Q' Kexpand.
            let mut kexp = Mat::<f64>::zeros(p, m);
            for bi in 0..nobr {
                for rr in 0..nrow {
                    for c in 0..m {
                        kexp[(bi * nrow + rr, c)] = k0[(rr, bi * m + c)];
                    }
                }
            }
            // Undo the block reversal of the first NOBR-1 blocks to get X.
            let mut x = out.h.clone();
            for bi in 0..nobr - 1 {
                for q2 in 0..l {
                    for c in 0..m {
                        x[(bi * l + q2, c)] = out.h[((nobr - 2 - bi) * l + q2, c)];
                    }
                }
            }
            let res: Mat<f64> = q.transpose() * (&q * &x - &kexp);
            assert!(res.norm_max() < 1e-9);
            let b = out.b.unwrap();
            let want: Mat<f64> = &pgal * out.h.as_ref().subrows(0, lnobr - l);
            assert!((&b - &want).norm_max() < 1e-12);
            assert!(out.d.is_some());
        }
    }

    #[test]
    fn n4sid_job_n() {
        let (nobr, n, m, l) = (3, 1, 2, 1);
        let lnobr = l * nobr;
        let mut ul = Mat::from_fn(n + l, lnobr, f);
        let pgal = Mat::from_fn(n, lnobr - l, |i, j| f(j, i));
        let mut k = Mat::from_fn(n + l, m * nobr, |i, j| f(i + 1, j + 2));
        let out = ib01py(
            Meth::N4sid, Ib01pyJob::N, nobr, n, m, l, 0, ul.as_mut(), Mat::<f64>::zeros(0, 0).as_ref(), &[],
            pgal.as_ref(), k.as_mut(), 0.0,
        )
        .unwrap();
        assert!(out.b.is_none() && out.rcond.is_none());
        assert_eq!(out.h.nrows(), lnobr);
    }

    #[test]
    fn bad_args() {
        let mut ul = Mat::<f64>::zeros(4, 4);
        let mut k = Mat::<f64>::zeros(4, 4);
        let z = Mat::<f64>::zeros(0, 0);
        let e = ib01py(Meth::Moesp, Ib01pyJob::N, 1, 1, 1, 1, 0, ul.as_mut(), z.as_ref(), &[], z.as_ref(), k.as_mut(), 0.0);
        assert_eq!(e.unwrap_err(), Error::IllegalArgument("NOBR"));
        let e = ib01py(Meth::Moesp, Ib01pyJob::N, 4, 4, 1, 1, 0, ul.as_mut(), z.as_ref(), &[], z.as_ref(), k.as_mut(), 0.0);
        assert_eq!(e.unwrap_err(), Error::IllegalArgument("N"));
    }
}
