//! IB01PD: system matrices and covariances from the processed triangular
//! factor of the block Hankel matrices (MOESP or N4SID) (SSS-IB01PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::{ib01px, ib01py, Ib01pxJob, Ib01pyJob, Meth};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dormqr::dormqr;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsm::dtrsm;
use crate::la::dtrtrs::dtrtrs;
use crate::la::level3::dgemm;
use crate::m::ma02::ma02ed;
use crate::m::mb02::{mb02qy, mb02ud};
use crate::m::mb03::{mb03od, JobQr};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Which system matrices are computed (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01pdJob {
    /// 'A': A, B, C and D.
    All,
    /// 'C': A and C.
    C,
    /// 'B': B only.
    B,
    /// 'D': B and D.
    D,
}

/// Results of [`ib01pd`].
#[derive(Debug, Clone)]
pub struct Ib01pdOut {
    /// B (N-by-M) when JOB is A, B or D.
    pub b: Option<Mat<f64>>,
    /// D (L-by-M) when JOB is A or D.
    pub d: Option<Mat<f64>>,
    /// State covariance Q (N-by-N) when covariances are computed.
    pub q: Option<Mat<f64>>,
    /// Output covariance Ry (L-by-L) when covariances are computed.
    pub ry: Option<Mat<f64>>,
    /// State-output cross-covariance S (N-by-L) when covariances are computed.
    pub s: Option<Mat<f64>>,
    /// Extended observability matrix (L*NOBR-by-N) for N4SID or with
    /// covariances (entries the Fortran routine does not set stay zero).
    pub o: Option<Mat<f64>>,
    /// Reciprocal condition numbers (Fortran DWORK(2:5)).
    pub rcond: [f64; 4],
    /// 0, 4 (rank deficient least squares) or 5 (zero residual covariance).
    pub iwarn: i32,
}

/// Unchecked view of an `nr`-by-`nc` block at 0-based `(i, j)` of a
/// column-major buffer with leading dimension `ld`.
///
/// Purpose: Reproduce the Fortran in-place use of R and DWORK, where blocks
/// written by one call are read by later calls.
/// Assumptions: The caller keeps the buffer alive and only creates views inside it.
unsafe fn vw<'a>(p: *mut f64, ld: usize, i: usize, j: usize, nr: usize, nc: usize) -> MatMut<'a, f64> {
    unsafe { MatMut::from_raw_parts_mut(p.add(i + j * ld), nr, nc, 1, ld as isize) }
}

/// Column-major forward element copy (Fortran DLACPY order); `part`
/// `Some(Upper/Lower)` restricts to that trapezoid of the source.
fn cp(src: MatRef<'_, f64>, mut dst: MatMut<'_, f64>, part: Option<Uplo>) {
    for j in 0..src.ncols() {
        for i in 0..src.nrows() {
            let ok = match part {
                None => true,
                Some(Uplo::Upper) => i <= j,
                Some(Uplo::Lower) => i >= j,
            };
            if ok {
                dst[(i, j)] = src[(i, j)];
            }
        }
    }
}

/// `b = a^T`, element by element (MA02AD 'Full').
fn tr(a: MatRef<'_, f64>, mut b: MatMut<'_, f64>) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            b[(j, i)] = a[(i, j)];
        }
    }
}

/// IB01PD: estimates (A, C), B, D and optionally the noise covariances from
/// the `2(M+L)NOBR` square processed factor `r` produced by IB01ND (or
/// IB01AD). `r` is used as workspace and partly overwritten. `a` (N-by-N)
/// and `c` (L-by-N) are outputs for JOB All / C and inputs for N4SID with
/// JOB B / D. `nsmpl` is the total number of samples (used for covariances).
/// `tol <= 0` selects default tolerances.
///
/// Errors: IllegalArgument for bad dimensions; Computation INFO = 2 (SVD
/// failure) or 3 (singular triangular factor), or the IB01PX / IB01PY
/// errors.
///
/// Purpose: System matrix estimation step of subspace identification.
/// Rationale: R and DWORK are kept as flat Fortran-layout buffers with the
/// same offsets, because later steps read blocks written (and sometimes
/// clobbered) by earlier ones.
/// Assumptions: The Fortran result with a large LDWORK.
/// Reference: Req: SSS-IB01PD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01pd(
    meth: Meth,
    job: Ib01pdJob,
    covariances: bool,
    nobr: usize,
    n: usize,
    m: usize,
    l: usize,
    nsmpl: usize,
    mut r: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ib01pdOut> {
    let moesp = meth == Meth::Moesp;
    let n4sid = !moesp;
    let withal = job == Ib01pdJob::All;
    let withc = job == Ib01pdJob::C || withal;
    let withd = job == Ib01pdJob::D || withal;
    let withb = job == Ib01pdJob::B || withd;
    let withco = covariances;
    let mnobr = m * nobr;
    let lnobr = l * nobr;
    let lmnobr = lnobr + mnobr;
    let lmmnob = lnobr + 2 * mnobr;
    let mnobrn = mnobr + n;
    let ldun2 = lnobr.saturating_sub(l);
    let ldunn = ldun2 * n;
    let lmmnol = lmmnob + l;
    let nr = 2 * lmnobr;
    let npl = n + l;
    let nn = n * n;
    if nobr <= 1 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    if n == 0 || n >= nobr {
        return Err(Error::IllegalArgument("N"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    if withco && nsmpl < nr {
        return Err(Error::IllegalArgument("NSMPL"));
    }
    if r.nrows() != nr || r.ncols() != nr {
        return Err(Error::IllegalArgument("R"));
    }
    if (withc || (withb && n4sid)) && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if (withc || (withb && n4sid)) && (c.nrows() != l || c.ncols() != n) {
        return Err(Error::IllegalArgument("C"));
    }
    let lnobrn = lnobr - n;

    // Flat Fortran-layout copies of R (LDR = NR) and DWORK.
    let mut rbuf = vec![0.0; nr * nr + nr + 2];
    for j in 0..nr {
        for i in 0..nr {
            rbuf[i + j * nr] = r[(i, j)];
        }
    }
    let mut dbuf = vec![0.0; 4 * ldunn + 4 * nn + 2 * nr * nr + 16 * (nr + n) + 64];
    let rp = rbuf.as_mut_ptr();
    let dp = dbuf.as_mut_ptr();
    // R(i, j), 1-based as in the Fortran.
    let rv = |i: usize, j: usize, nrr: usize, ncc: usize| unsafe { vw(rp, nr, i - 1, j - 1, nrr, ncc) };
    // DWORK(off) with leading dimension ld, 1-based.
    let dv = |off: usize, ld: usize, nrr: usize, ncc: usize| unsafe { vw(dp, ld.max(1), off - 1, 0, nrr, ncc) };
    let dsl = |off: usize, len: usize| -> &mut [f64] { unsafe { std::slice::from_raw_parts_mut(dp.add(off - 1), len) } };
    let info2 = || Error::Computation { info: 2, reason: "the SVD algorithm did not converge" };
    let info3 = || Error::Computation { info: 3, reason: "a singular upper triangular matrix was found" };

    let nr2 = mnobr + 1;
    let nr3 = lmnobr + 1;
    let nr4 = lmmnob + 1;
    let eps = dlamch(Mach::Precision);
    let thresh = eps.powf(2.0 / 3.0);
    let rcond2;
    let rcond3;
    let mut rcond4 = 1.0;
    let mut iwarn = 0;
    let mut bout = None;
    let mut dout = None;
    let mut q = None;
    let mut ry = None;
    let mut s = None;
    let mut o = Mat::<f64>::zeros(lnobr, n);

    let igal = 1;
    cp(rv(nr2, nr2, ldun2, n).as_ref(), dv(igal, ldun2, ldun2, n), None);
    let itau1 = igal + ldunn;
    let mut jwork = itau1 + n;
    let mut ldw = jwork;
    let t = dgeqrf(dv(igal, ldun2, ldun2, n));
    dsl(itau1, n).copy_from_slice(&t);
    let rcond1 = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, dv(igal, ldun2, n, n).as_ref());
    let toll1 = if tol <= 0.0 { nn as f64 * eps } else { tol };
    let mut jobp = (m > 0 && withb) || n4sid;
    let jobpy_d = withal || job == Ib01pdJob::D;
    let mut rank = 0usize;
    let mut iu = 0usize;
    let mut isv = 0usize;

    let mut skip_rest = false;
    if moesp {
        let mut ncol = 0;
        let iun2 = jwork;
        if withc {
            cp(rv(nr2, nr2, l, n).as_ref(), c.as_mut(), None);
            cp(rv(nr2 + l, nr2, ldun2, n).as_ref(), dv(iun2, ldun2, ldun2, n), None);
            dormqr(Side::Left, Trans::Yes, dv(igal, ldun2, ldun2, n).as_ref(), dsl(itau1, n), dv(iun2, ldun2, ldun2, n));
            cp(dv(iun2, ldun2, n, n).as_ref(), a.as_mut(), None);
            ncol = n;
            jwork = iun2;
        }
        if rcond1 > toll1.max(thresh) {
            if withc {
                dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, dv(igal, ldun2, n, n).as_ref(), a.as_mut()).map_err(|_| info3())?;
            }
            rank = n;
        } else {
            iu = iun2;
            isv = iu + nn;
            jwork = isv + n;
            let ihous;
            if m > 0 && withb {
                ihous = jwork;
                jwork = ihous + ldunn;
                cp(dv(igal, ldun2, ldun2, n).as_ref(), dv(ihous, ldun2, ldun2, n), Some(Uplo::Lower));
            } else {
                ihous = igal;
            }
            let mut bdum = Mat::<f64>::zeros(n, 0);
            let bmat = if ncol > 0 { a.as_mut() } else { bdum.as_mut() };
            rank = mb02ud(
                false,
                Side::Left,
                Trans::No,
                jobp,
                1.0,
                toll1,
                0,
                dv(igal, ldun2, n, n),
                dv(iu, n, n, n),
                dsl(isv, n),
                bmat,
                rv(nr3, nr2, n, n),
            )
            .map_err(|_| info2())?;
            if rank == 0 {
                jobp = false;
            } else if m > 0 && withb {
                rv(nr3, nr2 + n, n, ldun2 - n).fill(0.0);
                dormqr(Side::Right, Trans::Yes, dv(ihous, ldun2, ldun2, n).as_ref(), dsl(itau1, n), rv(nr3, nr2, n, ldun2));
                if withco {
                    cp(rv(nr3, nr2, n, ldun2).as_ref(), dv(igal, n, n, ldun2), None);
                }
                jwork = iun2;
            }
            ldw = jwork;
        }
        if m > 0 && withb {
            rcond2 = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, rv(nr3, 1, mnobr, mnobr).as_ref());
            let toll = if tol <= 0.0 { (mnobr * mnobr) as f64 * eps } else { tol };
            dgemm(Trans::Yes, Trans::Yes, 1.0, rv(nr2, nr2 + n, lnobr, lnobrn).as_ref(), rv(1, nr2, mnobr, lnobr).as_ref(), 0.0, rv(nr2, nr3, lnobrn, mnobr));
            if rcond2 > toll.max(thresh) {
                dtrsm(Side::Right, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, rv(nr3, 1, mnobr, mnobr).as_ref(), rv(nr2, nr3, lnobrn, mnobr));
            } else {
                let isv2 = ldw;
                mb02ud(
                    false,
                    Side::Right,
                    Trans::Yes,
                    false,
                    1.0,
                    toll,
                    0,
                    rv(nr3, 1, mnobr, mnobr),
                    rv(nr3, nr3, mnobr, mnobr),
                    dsl(isv2, mnobr),
                    rv(nr2, nr3, lnobrn, mnobr),
                    Mat::<f64>::zeros(0, 0).as_mut(),
                )
                .map_err(|_| info2())?;
            }
            if withco {
                cp(rv(nr2, nr2, lnobr, n).as_ref(), o.as_mut(), None);
            }
            let pyjob = if jobpy_d { Ib01pyJob::D } else { Ib01pyJob::B };
            let out = ib01py(
                meth,
                pyjob,
                nobr,
                n,
                m,
                l,
                rank,
                rv(nr2, nr2, lnobr, lnobr),
                dv(igal, ldun2, ldun2, n).as_ref(),
                dsl(itau1, n),
                rv(nr3, nr2, n, ldun2).as_ref(),
                rv(nr2, nr3, lnobrn, mnobr),
                tol,
            )?;
            iwarn = out.iwarn;
            if let Some(rc) = out.rcond {
                rcond4 = rc;
            }
            bout = out.b;
            dout = out.d;
            if withco {
                cp(o.as_ref(), rv(nr2, 1, lnobr, n), None);
            }
        } else {
            rcond2 = 1.0;
        }
        if !withco {
            rcond3 = 1.0;
            skip_rest = true;
        } else {
            rcond3 = 0.0;
        }
    } else {
        rcond2 = 1.0;
        rcond3 = 0.0;
    }
    let mut rcond3 = rcond3;

    if !skip_rest {
        if n4sid || (withc && !withal) {
            if m > 0 {
                cp(rv(nr2, nr2, lnobr, n).as_ref(), rv(nr2, 1, lnobr, n), None);
            }
            cp(rv(nr2, nr2, lnobr, n).as_ref(), o.as_mut(), None);
        }
        let itau2 = ldw;
        jwork = itau2 + n;
        let t = dgeqrf(rv(nr2, 1, lnobr, n));
        dsl(itau2, n).copy_from_slice(&t);
        if moesp || (withb && !withal) {
            tr(rv(1, nr4, lmmnob, lnobr).as_ref(), rv(nr4, 1, lnobr, lmmnob));
        }
        dormqr(Side::Left, Trans::Yes, rv(nr2, 1, lnobr, n).as_ref(), dsl(itau2, n), rv(nr4, 1, lnobr, lmmnob));
        dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, rv(nr2, 1, n, n).as_ref(), rv(nr4, 1, n, lmmnob)).map_err(|_| info3())?;
        tr(rv(nr4, 1, n, lmmnob).as_ref(), rv(1, nr2, lmmnob, n));
        let mut nr4mn = nr4 - n;
        let nr4pl = nr4 + l;
        let mut nrow = lmmnol;
        let shift = m == 0 && lnobr < 2 * n;
        if rcond1 > toll1.max(thresh) {
            tr(rv(1, nr4pl, lmmnol, ldun2).as_ref(), rv(nr4pl, 1, ldun2, lmmnol));
            dormqr(Side::Left, Trans::Yes, dv(igal, ldun2, ldun2, n).as_ref(), dsl(itau1, n), rv(nr4pl, 1, ldun2, lmmnol));
            dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, dv(igal, ldun2, n, n).as_ref(), rv(nr4pl, 1, n, lmmnol)).map_err(|_| info3())?;
            if shift {
                nr4mn = nr4;
                for i in (0..l).rev() {
                    cp(rv(1, nr4 + i, lmmnol, 1).as_ref(), rv(1, nr4 + n + i, lmmnol, 1), None);
                }
            }
            tr(rv(nr4pl, 1, n, lmmnol).as_ref(), rv(1, nr4mn, lmmnol, n));
            nrow = 0;
        }
        if n4sid || nrow > 0 {
            let fact;
            let mut ihous = 0;
            if moesp {
                fact = true;
                if m > 0 && withb {
                    cp(dv(igal, n, n, ldun2).as_ref(), rv(nr4pl, nr2, n, ldun2), None);
                }
            } else {
                ihous = jwork;
                cp(dv(igal, ldun2, ldun2, n).as_ref(), dv(ihous, ldun2, ldun2, n), Some(Uplo::Lower));
                fact = false;
                iu = ihous + ldunn;
                isv = iu + nn;
                jwork = isv + n;
            }
            let res = mb02ud(
                fact,
                Side::Right,
                Trans::Yes,
                jobp,
                1.0,
                toll1,
                rank,
                dv(igal, ldun2, n, n),
                dv(iu, n, n, n),
                dsl(isv, n),
                rv(1, nr4pl, nrow, n),
                rv(nr4pl, nr2, n, n),
            );
            if nrow > 0 {
                if shift {
                    nr4mn = nr4;
                    cp(rv(1, nr4, lmmnol, l).as_ref(), rv(1, nr4 - l, lmmnol, l), None);
                    cp(rv(1, nr4pl, lmmnol, n).as_ref(), rv(1, nr4mn, lmmnol, n), None);
                    cp(rv(1, nr4 - l, lmmnol, l).as_ref(), rv(1, nr4 + n, lmmnol, l), None);
                } else {
                    cp(rv(1, nr4pl, lmmnol, n).as_ref(), rv(1, nr4mn, lmmnol, n), None);
                }
            }
            if n4sid {
                rank = res.map_err(|_| info2())?;
                let _ = rank;
                rv(nr4pl, nr2 + n, n, ldun2 - n).fill(0.0);
                dormqr(Side::Right, Trans::Yes, dv(ihous, ldun2, ldun2, n).as_ref(), dsl(itau1, n), rv(nr4pl, nr2, n, ldun2));
            }
        }
        let itau = if moesp {
            1
        } else {
            let t: Vec<f64> = dsl(itau2, n).to_vec();
            dsl(1, n).copy_from_slice(&t);
            n + 1
        };
        let t = dgeqrf(rv(nr2, nr2, lmnobr, n));
        dsl(itau, n).copy_from_slice(&t);
        dormqr(Side::Left, Trans::Yes, rv(nr2, nr2, lmnobr, n).as_ref(), dsl(itau, n), rv(nr2, nr4mn, lmnobr, npl));
        if l > 1 {
            let mut z = rv(nr4 + 1, nr4, l - 1, l - 1);
            for j in 0..l - 1 {
                for i in j..l - 1 {
                    z[(i, j)] = 0.0;
                }
            }
        }
        rcond3 = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, rv(1, 1, mnobrn, mnobrn).as_ref());
        let toll = if tol <= 0.0 { (mnobrn * mnobrn) as f64 * eps } else { tol };
        let fullr;
        let mut rankm;
        let mut jpvt = vec![0usize; mnobrn];
        if rcond3 > toll.max(thresh) {
            fullr = true;
            rankm = mnobrn;
            if n4sid {
                dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, rv(nr2, nr2, n, n).as_ref(), rv(nr2, nr4mn, n, npl));
            }
        } else {
            fullr = false;
            if n4sid && m > 0 && withb {
                cp(rv(nr2, 1, lnobr, n).as_ref(), rv(nr4, 1, lnobr, n), None);
            }
            {
                let mut z = rv(1, 1, mnobrn, mnobrn);
                for j in 0..mnobrn {
                    for i in j + 1..mnobrn {
                        z[(i, j)] = 0.0;
                    }
                }
            }
            let q3 = mb03od(JobQr::Factor, rv(1, 1, mnobrn, mnobrn), &vec![false; mnobrn], toll, 0.0)?;
            rankm = q3.rank;
            jpvt = q3.jpvt;
            dsl(itau, mnobrn).copy_from_slice(&q3.tau);
            dormqr(Side::Left, Trans::Yes, rv(1, 1, mnobrn, mnobrn).as_ref(), dsl(itau, mnobrn), rv(1, nr4mn, mnobrn, npl));
        }
        if withco {
            let rnrm = 1.0 / nsmpl as f64;
            let k = lmmnol - rankm;
            let src = rv(rankm + 1, nr4mn, k, npl);
            // Reference BLAS DSYRK('U','T') order with BETA = 0 (source and target may overlap).
            let mut tmp = Mat::<f64>::zeros(0, 0);
            let mut dst = if moesp {
                rv(1, 1, npl, npl)
            } else {
                tmp = Mat::zeros(npl, npl);
                tmp.as_mut()
            };
            for j in 0..npl {
                for i in 0..=j {
                    let mut t = 0.0;
                    for p in 0..k {
                        t += src[(p, i)] * src[(p, j)];
                    }
                    dst[(i, j)] = rnrm * t;
                }
            }
            let mut qq = Mat::<f64>::zeros(n, n);
            let mut ss = Mat::<f64>::zeros(n, l);
            let mut rr = Mat::<f64>::zeros(l, l);
            cp(dst.as_ref().submatrix(0, 0, n, n), qq.as_mut(), Some(Uplo::Upper));
            cp(dst.as_ref().submatrix(0, n, n, l), ss.as_mut(), None);
            cp(dst.as_ref().submatrix(n, n, l, l), rr.as_mut(), Some(Uplo::Upper));
            let _ = &tmp;
            ma02ed(Uplo::Upper, qq.as_mut())?;
            ma02ed(Uplo::Upper, rr.as_mut())?;
            let rn = dlange(Norm::One, rv(rankm + 1, nr4mn, k, npl).as_ref());
            if rn < thresh {
                iwarn = 5;
            }
            q = Some(qq);
            s = Some(ss);
            ry = Some(rr);
        }
        if n4sid {
            if !fullr {
                iwarn = 4;
                rankm = mb03od(JobQr::Given, rv(nr2, nr2, n, n), &[], toll1, 0.0)?.rank;
                if jpvt[..n].iter().any(|&p| p >= n) {
                    return Err(Error::Computation { info: 1, reason: "column permutation out of range (Fortran reuses the MNOBR+N pivots)" });
                }
                let t = mb02qy(rankm, rv(nr2, nr2, n, n), &jpvt[..n], rv(nr2, nr4mn, n, npl))?;
                dsl(itau + mnobr, t.len()).copy_from_slice(&t);
                if m > 0 && withb {
                    cp(rv(nr4, 1, lnobr, n).as_ref(), rv(nr2, 1, lnobr, n), None);
                }
            }
            if withc {
                tr(rv(nr2, nr4mn, n, n).as_ref(), a.as_mut());
                tr(rv(nr2, nr4mn + n, n, l).as_ref(), c.as_mut());
            } else {
                tr(a.as_ref(), rv(nr2, nr4mn, n, n));
                tr(c.as_ref(), rv(nr2, nr4mn + n, l, n));
            }
            if m > 0 && withb {
                dgemm(Trans::No, Trans::No, -1.0, rv(1, nr2, mnobr, n).as_ref(), rv(nr2, nr4mn, n, npl).as_ref(), 1.0, rv(1, nr4mn, mnobr, npl));
                cp(a.as_ref(), rv(nr2, nr4, n, n), None);
                cp(c.as_ref(), rv(nr2 + n, nr4, l, n), None);
                dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, rv(nr2, 1, n, n).as_ref(), rv(nr2, nr4, npl, n));
                rv(nr2, nr4 + n, npl, lnobrn).fill(0.0);
                dormqr(Side::Right, Trans::Yes, rv(nr2, 1, lnobr, n).as_ref(), dsl(1, n), rv(nr2, nr4, npl, lnobr));
                tr(rv(1, nr4mn, mnobr, npl).as_ref(), rv(nr2, nr3, npl, mnobr));
                let pxjob = if jobpy_d { Ib01pxJob::D } else { Ib01pxJob::B };
                let out = ib01px(
                    pxjob,
                    nobr,
                    rv(1, 1, mnobr, mnobr),
                    o.as_ref(),
                    rv(nr2, nr4, npl, lnobr),
                    rv(nr4pl, nr2, n, ldun2).as_ref(),
                    rv(nr2, nr3, npl, mnobr).as_ref(),
                    tol,
                )?;
                iwarn = iwarn.max(out.iwarn);
                rcond4 = out.rcond;
                bout = Some(out.b);
                dout = out.d;
            }
        }
    }
    let _ = jwork;
    if m == 0 && withb {
        bout = Some(Mat::zeros(n, 0));
        if withd {
            dout = Some(Mat::zeros(l, 0));
        }
    }
    if !withd {
        dout = None;
    }
    for j in 0..nr {
        for i in 0..nr {
            r[(i, j)] = rbuf[i + j * nr];
        }
    }
    Ok(Ib01pdOut {
        b: if withb { bout } else { None },
        d: dout,
        q,
        ry,
        s,
        o: if withco || n4sid { Some(o) } else { None },
        rcond: [rcond1, rcond2, rcond3, rcond4],
        iwarn,
    })
}
