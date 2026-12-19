//! IB01ND: SVD of the processed triangular factor of the block Hankel
//! matrices, revealing the system order (SSS-IB01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dormqr::dormqr;
use crate::la::dtrcon::dtrcon;
use crate::la::dlange::Norm;
use crate::m::mb03::{mb03od, JobQr};
use crate::m::mb03::mb03ud;
use crate::m::mb04::mb04id;
use crate::m::mb04::mb04iy;
use crate::m::mb04::mb04od;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Subspace identification method (Fortran METH).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Meth {
    /// 'M': MOESP with past inputs and outputs.
    Moesp,
    /// 'N': N4SID.
    N4sid,
}

/// Results of [`ib01nd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ib01ndOut {
    /// Singular values (length `L*NOBR`, descending).
    pub sv: Vec<f64>,
    /// For N4SID, the reciprocal condition numbers of the triangular
    /// factors of `U_f` and `r_1` (Fortran DWORK(2:3)); `None` for MOESP.
    pub rcond: Option<[f64; 2]>,
    /// 0, or 4 / 5 when the N4SID least squares problems are rank deficient.
    pub iwarn: i32,
}

/// Owned copy of the `nr`-by-`nc` block of `r` at `(i, j)`.
fn blk(r: &MatMut<'_, f64>, i: usize, j: usize, nr: usize, nc: usize) -> Mat<f64> {
    r.as_ref().submatrix(i, j, nr, nc).to_owned()
}

/// Write `b` into `r` at `(i, j)`; `part` restricts to the upper (`Some(Upper)`),
/// lower (`Some(Lower)`, diagonal included) or full (`None`) part of `b`.
fn put(r: &mut MatMut<'_, f64>, i: usize, j: usize, b: &Mat<f64>, part: Option<Uplo>) {
    for c in 0..b.ncols() {
        for q in 0..b.nrows() {
            let ok = match part {
                None => true,
                Some(Uplo::Upper) => q <= c,
                Some(Uplo::Lower) => q >= c,
            };
            if ok {
                r[(i + q, j + c)] = b[(q, c)];
            }
        }
    }
}

/// IB01ND: on entry the leading `2(m+l)nobr` square upper triangle of `r`
/// holds the R factor of the concatenated block Hankel matrices (IB01MD).
/// On exit `r` holds the processed factor S (S_22: left singular vectors,
/// see the SLICOT documentation for the other blocks). `r` must have
/// `2(m+l)nobr` columns and at least `2(m+l)nobr` rows (and `3*m*nobr` rows
/// for MOESP with `jobd_moesp`). `jobd_moesp` is Fortran JOBD = 'M' (not used
/// for N4SID). `tol` is used for N4SID only (`tol <= 0` selects `m*n*EPS`).
///
/// Purpose: System order revealing SVD for subspace identification.
/// Rationale: Overlapping in-place Fortran block operations are done through owned block copies.
/// Reference: Req: SSS-IB01ND, plans/20261218_173616_complete-slicot-port.md
pub fn ib01nd(
    meth: Meth,
    jobd_moesp: bool,
    nobr: usize,
    m: usize,
    l: usize,
    mut r: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ib01ndOut> {
    let moesp = meth == Meth::Moesp;
    let jobdm = moesp && jobd_moesp;
    if nobr == 0 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    let mnobr = m * nobr;
    let lnobr = l * nobr;
    let llnobr = 2 * lnobr;
    let lmnobr = lnobr + mnobr;
    let mmnobr = 2 * mnobr;
    let lmmnob = mmnobr + lnobr;
    let nr = 2 * lmnobr;
    if r.ncols() != nr || r.nrows() < nr || (jobdm && r.nrows() < 3 * mnobr) {
        return Err(Error::IllegalArgument("R"));
    }
    // 0-based starts of the block columns.
    let (nr2, nr3, nr4) = (mnobr, mmnobr, lmmnob);
    let mut iwarn = 0;
    let mut rcond = None;

    if moesp {
        if m > 0 && jobdm {
            let t = blk(&r, 0, 0, mnobr, mnobr);
            put(&mut r, nr3, nr2, &t, Some(Uplo::Upper));
            let t = blk(&r, 0, nr4, mnobr, lnobr);
            put(&mut r, nr3, nr3, &t, None);
            let mut rr = blk(&r, nr2, nr2, mnobr, mnobr);
            let mut aa = blk(&r, nr3, nr2, mnobr, mnobr);
            let mut bb = blk(&r, nr2, nr3, mnobr, lnobr);
            let mut cc = blk(&r, nr3, nr3, mnobr, lnobr);
            mb04od(Uplo::Upper, rr.as_mut(), aa.as_mut(), bb.as_mut(), cc.as_mut())?;
            put(&mut r, nr2, nr2, &rr, None);
            put(&mut r, nr3, nr2, &aa, None);
            put(&mut r, nr2, nr3, &bb, None);
            put(&mut r, nr3, nr3, &cc, None);
            let mut aa = blk(&r, 0, nr2, mmnobr, mnobr);
            let mut bb = blk(&r, 0, nr3, mmnobr, lnobr);
            mb04id(mnobr - 1, aa.as_mut(), bb.as_mut())?;
            put(&mut r, 0, nr2, &aa, None);
            put(&mut r, 0, nr3, &bb, None);
            put(&mut r, lmnobr, 0, &aa.submatrix(0, 0, mnobr, mnobr).to_owned(), Some(Uplo::Upper));
            put(&mut r, 0, nr2, &bb.submatrix(0, 0, mnobr, lnobr).to_owned(), None);
        }
        let t = blk(&r, nr2, nr4, lmnobr, lnobr);
        put(&mut r, nr2, nr2, &t, None);
        dgeqrf(r.as_mut().submatrix_mut(nr2, nr2, lmnobr, lnobr));
    } else {
        let llmnob = llnobr + mnobr;
        let mut toll = tol;
        let eps = dlamch(Mach::Precision);
        let thresh = eps.powf(2.0 / 3.0);
        let rcond1;
        if m > 0 {
            for i in 0..mnobr {
                for q in 0..=i {
                    let t = r[(q, i)];
                    r[(q, i)] = r[(q, mnobr + i)];
                    r[(q, mnobr + i)] = t;
                }
                for q in 0..mnobr {
                    r[(i + 1 + q, i)] = r[(i + 1 + q, mnobr + i)];
                }
                for q in i + 1..mmnobr {
                    r[(q, mnobr + i)] = 0.0;
                }
            }
            let mut aa = blk(&r, 0, 0, mmnobr, mnobr);
            let mut bb = blk(&r, 0, nr2, mmnobr, llmnob);
            let tau = mb04id(mnobr - 1, aa.as_mut(), bb.as_mut())?;
            put(&mut r, 0, 0, &aa, None);
            put(&mut r, 0, nr2, &bb, None);
            let t = blk(&r, 0, nr4, lmmnob, lnobr);
            put(&mut r, nr4, 0, &t.transpose().to_owned(), None);
            rcond1 = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, r.as_ref().submatrix(0, 0, mnobr, mnobr));
            if toll <= 0.0 {
                toll = (mnobr * mnobr) as f64 * eps;
            }
            if rcond1 > toll.max(thresh) {
                r.as_mut().submatrix_mut(0, nr2, mnobr, llmnob).fill(0.0);
            } else {
                for i in 0..mnobr - 1 {
                    for j in (mnobr..mmnobr).rev() {
                        r[(j, i)] = r[(j - mnobr + i + 1, i)];
                    }
                    for q in i + 1..mnobr {
                        r[(q, i)] = 0.0;
                    }
                }
                let res = mb03od(
                    JobQr::Factor,
                    r.as_mut().submatrix_mut(0, 0, mnobr, mnobr),
                    &vec![false; mnobr],
                    toll,
                    0.0,
                )?;
                let a = blk(&r, 0, 0, mnobr, mnobr);
                let mut c = blk(&r, 0, nr2, mnobr, llmnob);
                dormqr(Side::Left, Trans::Yes, a.as_ref(), &res.tau, c.as_mut());
                if res.rank < mnobr {
                    iwarn = 4;
                }
                c.as_mut().submatrix_mut(0, 0, res.rank, llmnob).fill(0.0);
                dormqr(Side::Left, Trans::No, a.as_ref(), &res.tau, c.as_mut());
                put(&mut r, 0, nr2, &c, None);
                for i in 0..mnobr - 1 {
                    for j in mnobr..mmnobr {
                        r[(j - mnobr + i + 1, i)] = r[(j, i)];
                    }
                }
            }
            let a = blk(&r, 0, 0, mmnobr, mnobr);
            let mut c = blk(&r, 0, nr2, mmnobr, llmnob);
            mb04iy(Side::Left, Trans::No, mnobr - 1, a.as_ref(), &tau, c.as_mut())?;
            put(&mut r, 0, nr2, &c, None);
        } else {
            let t = blk(&r, 0, nr4, lmmnob, lnobr);
            put(&mut r, nr4, 0, &t.transpose().to_owned(), None);
            rcond1 = 1.0;
        }
        let tau = dgeqrf(r.as_mut().submatrix_mut(0, nr2, mmnobr, mnobr));
        {
            let a = blk(&r, 0, nr2, mmnobr, mnobr);
            dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, r.as_mut().submatrix_mut(0, nr3, mmnobr, llnobr));
        }
        let mut nrsave = nr2;
        let mut aa = blk(&r, nr2, nr3, lmnobr, lnobr);
        let mut bb = blk(&r, nr2, nr4, lmnobr, lnobr);
        let tau2 = mb04id(lnobr - 1, aa.as_mut(), bb.as_mut())?;
        put(&mut r, nr2, nr3, &aa, None);
        put(&mut r, nr2, nr4, &bb, None);
        let rcond2 = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, r.as_ref().submatrix(0, nr2, lmnobr, lmnobr));
        if tol <= 0.0 {
            toll = (lmnobr * lmnobr) as f64 * eps;
        }
        if rcond2 <= toll.max(thresh) {
            if m > 0 {
                let t = blk(&r, 1, nr2, mmnobr - 1, mnobr);
                put(&mut r, 1, 0, &t, Some(Uplo::Lower));
                nrsave = 0;
                for i in nr2 + 1..=lmnobr {
                    for q in 0..mnobr {
                        r[(mnobr + i - 1, q)] = r[(i + q, mnobr + i - 1)];
                    }
                }
            }
            for j in 0..lmnobr - 1 {
                for q in j..lmnobr - 1 {
                    r[(1 + q, nr2 + j)] = 0.0;
                }
            }
            let res = mb03od(
                JobQr::Factor,
                r.as_mut().submatrix_mut(0, nr2, lmnobr, lmnobr),
                &vec![false; lmnobr],
                toll,
                0.0,
            )?;
            let a = blk(&r, 0, nr2, lmnobr, lmnobr);
            let mut c = blk(&r, 0, nr4, lmnobr, lnobr);
            dormqr(Side::Left, Trans::Yes, a.as_ref(), &res.tau, c.as_mut());
            if res.rank < lmnobr {
                iwarn = 5;
            }
            c.as_mut().submatrix_mut(res.rank, 0, lmnobr - res.rank, lnobr).fill(0.0);
            dormqr(Side::Left, Trans::No, a.as_ref(), &res.tau, c.as_mut());
            put(&mut r, 0, nr4, &c, None);
            if m > 0 {
                for i in nr2 + 1..=lmnobr {
                    for q in 0..mnobr {
                        r[(i + q, mnobr + i - 1)] = r[(mnobr + i - 1, q)];
                    }
                }
            }
        }
        let a = blk(&r, nr2, nr3, lmnobr, lnobr);
        let mut c = blk(&r, nr2, nr4, lmnobr, lnobr);
        mb04iy(Side::Left, Trans::No, lnobr - 1, a.as_ref(), &tau2, c.as_mut())?;
        put(&mut r, nr2, nr4, &c, None);
        let a = blk(&r, 0, nrsave, mmnobr, mnobr);
        let mut c = blk(&r, 0, nr4, mmnobr, lnobr);
        dormqr(Side::Left, Trans::No, a.as_ref(), &tau, c.as_mut());
        put(&mut r, 0, nr4, &c, None);
        dgeqrf(r.as_mut().submatrix_mut(0, nr4, lmmnob, lnobr));
        let t = blk(&r, 0, nr4, lnobr, lnobr);
        put(&mut r, nr2, nr2, &t, Some(Uplo::Upper));
        let t = blk(&r, nr4, 0, lnobr, lmmnob);
        put(&mut r, 0, nr4, &t.transpose().to_owned(), None);
        rcond = Some([rcond1, rcond2]);
    }

    let (sv, _) = mb03ud(false, true, r.as_mut().submatrix_mut(nr2, nr2, lnobr, lnobr)).map_err(|e| match e {
        Error::Computation { .. } => Error::Computation { info: 2, reason: "the SVD algorithm did not converge" },
        e => e,
    })?;
    // P' -> P (Fortran loop 70).
    let t = blk(&r, nr2, nr2, lnobr, lnobr);
    put(&mut r, nr2, nr2, &t.transpose().to_owned(), None);
    Ok(Ib01ndOut { sv, rcond, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rmat(nr: usize, rows: usize) -> Mat<f64> {
        Mat::from_fn(rows, nr, |i, j| {
            if i <= j && i < nr {
                let v = ((i * 7 + j * 13 + 3) % 17) as f64 - 8.0;
                if i == j {
                    v.abs() + 10.0
                } else {
                    v / 4.0
                }
            } else {
                0.0
            }
        })
    }

    fn sv_of(a: Mat<f64>) -> Vec<f64> {
        let s = a.as_ref().singular_values().unwrap();
        s
    }

    #[test]
    fn moesp_sv_match_r24_r34() {
        let (nobr, m, l) = (3, 1, 2);
        let nr = 2 * (m + l) * nobr;
        for jobd in [false, true] {
            let mut r = rmat(nr, nr.max(3 * m * nobr));
            let (mn, ln) = (m * nobr, l * nobr);
            let blkm = r.as_ref().submatrix(mn, 2 * mn + ln, mn + ln, ln).to_owned();
            let want = sv_of(blkm);
            let out = ib01nd(Meth::Moesp, jobd, nobr, m, l, r.as_mut(), 0.0).unwrap();
            assert!(out.rcond.is_none());
            for (a, b) in out.sv.iter().zip(want.iter()) {
                assert!((a - b).abs() < 1e-10 * want[0]);
            }
            // S_22 is orthogonal.
            let u = r.as_ref().submatrix(mn, mn, ln, ln);
            let e = u.transpose() * u - Mat::<f64>::identity(ln, ln);
            assert!(e.norm_max() < 1e-12);
        }
    }

    #[test]
    fn n4sid_runs() {
        let (nobr, m, l) = (3, 1, 1);
        let nr = 2 * (m + l) * nobr;
        let mut r = rmat(nr, nr);
        let out = ib01nd(Meth::N4sid, false, nobr, m, l, r.as_mut(), 0.0).unwrap();
        let rc = out.rcond.unwrap();
        assert!(rc[0] > 0.0 && rc[0] <= 1.0 && rc[1] > 0.0 && rc[1] <= 1.0);
        assert_eq!(out.sv.len(), l * nobr);
        assert!(out.sv.windows(2).all(|w| w[0] >= w[1]));
        // Rank-deficiency path (forced by a large tolerance).
        let mut r = rmat(nr, nr);
        let out2 = ib01nd(Meth::N4sid, false, nobr, m, l, r.as_mut(), 0.99).unwrap();
        assert!(out2.iwarn == 4 || out2.iwarn == 5);
        // M = 0.
        let mut r = rmat(2 * l * nobr, 2 * l * nobr);
        assert!(ib01nd(Meth::N4sid, false, nobr, 0, l, r.as_mut(), 0.0).is_ok());
    }

    #[test]
    fn bad_args() {
        let mut r = Mat::<f64>::zeros(4, 4);
        assert_eq!(ib01nd(Meth::Moesp, false, 0, 1, 1, r.as_mut(), 0.0), Err(Error::IllegalArgument("NOBR")));
        assert_eq!(ib01nd(Meth::Moesp, false, 1, 1, 0, r.as_mut(), 0.0), Err(Error::IllegalArgument("L")));
        assert_eq!(ib01nd(Meth::Moesp, false, 2, 1, 1, r.as_mut(), 0.0), Err(Error::IllegalArgument("R")));
    }
}
