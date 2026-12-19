//! IB01BD: system matrices, noise covariances and Kalman gain from the
//! processed triangular factor of the block Hankel matrices (SSS-IB01BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::ib01pd::{ib01pd, Ib01pdJob};
use super::Meth;
use crate::error::{Error, Result};
use crate::s::sb02::{sb02mt, sb02nd, sb02rd, Hinv, RFact, Sb02mtFact, Sb02qdFact, Sb02qdLyapun, Sb02rdJob, Scal, Sort};
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatMut};

/// Identification method (Fortran METH).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01bdMeth {
    /// 'M': MOESP.
    Moesp,
    /// 'N': N4SID.
    N4sid,
    /// 'C': MOESP for A and C, N4SID for B and D.
    Combined,
}

/// Covariance / Kalman gain request (Fortran JOBCK).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01bdJobck {
    /// 'C': covariances only.
    Covariances,
    /// 'K': covariances and the Kalman gain.
    Kalman,
    /// 'N': neither.
    None,
}

/// Results of [`ib01bd`].
#[derive(Debug, Clone)]
pub struct Ib01bdOut {
    /// B (N-by-M) when JOB is All, B or D.
    pub b: Option<Mat<f64>>,
    /// D (L-by-M) when JOB is All or D.
    pub d: Option<Mat<f64>>,
    /// State covariance Q (N-by-N) for `Covariances` / `Kalman`.
    pub q: Option<Mat<f64>>,
    /// Output covariance Ry (L-by-L).
    pub ry: Option<Mat<f64>>,
    /// State-output cross-covariance S (N-by-L).
    pub s: Option<Mat<f64>>,
    /// Kalman gain K (N-by-L) for `Kalman`.
    pub k: Option<Mat<f64>>,
    /// Fortran DWORK(2:5).
    pub rcond: [f64; 4],
    /// Fortran DWORK(6:13) for `Kalman`.
    pub kalman_rcond: Option<[f64; 8]>,
    /// 0, 4 (rank-deficient least squares) or 5 (covariances too small, K = 0).
    pub iwarn: i32,
}

/// IB01BD: estimate (A, C), B, D, the noise covariances and the Kalman
/// gain from the `2(M+L)NOBR` square factor `r` computed by IB01AD.
/// `r` is used as workspace. `a` (N-by-N) and `c` (L-by-N) are outputs for
/// JOB All / C and inputs for N4SID / Combined with JOB B / D and for the
/// Kalman gain. `nsmpl` is the total number of samples.
///
/// Errors: IllegalArgument for bad dimensions; Computation INFO 2/3 and the
/// IB01PD errors, 3 (Ry singular), 4..=9 (SB02RD INFO 1..=6 plus 3),
/// 10 (eigenvalues of X did not converge).
///
/// Purpose: Port of SLICOT IB01BD, the driver of the system estimation step.
/// Rationale: Same calls as the Fortran: IB01PD (twice for Combined), then
/// SB02MT, SB02RD and SB02ND on transposed copies for the Kalman gain.
/// Assumptions: The Fortran result with a large LDWORK.
/// Constraints: no workspace arguments; with `Kalman`, `a` and `c` must have
/// their full sizes even for MOESP JOB B / D (the Fortran reads them anyway).
/// Reference: Req: SSS-IB01BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01bd(
    meth: Ib01bdMeth,
    job: Ib01pdJob,
    jobck: Ib01bdJobck,
    nobr: usize,
    n: usize,
    m: usize,
    l: usize,
    nsmpl: usize,
    mut r: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ib01bdOut> {
    let withal = job == Ib01pdJob::All;
    let withc = job == Ib01pdJob::C || withal;
    let withd = job == Ib01pdJob::D || withal;
    let withb = job == Ib01pdJob::B || withd;
    let withk = jobck == Ib01bdJobck::Kalman;
    let withco = jobck != Ib01bdJobck::None;
    let nr = 2 * (m + l) * nobr;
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
    let need_ac = withc || (withb && meth != Ib01bdMeth::Moesp) || withk;
    if need_ac && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if need_ac && (c.nrows() != l || c.ncols() != n) {
        return Err(Error::IllegalArgument("C"));
    }

    let mut out = Ib01bdOut { b: None, d: None, q: None, ry: None, s: None, k: None, rcond: [0.0; 4], kalman_rcond: None, iwarn: 0 };
    let take = |p: super::ib01pd::Ib01pdOut, out: &mut Ib01bdOut| {
        out.b = p.b.or(out.b.take());
        out.d = p.d.or(out.d.take());
        out.q = p.q.or(out.q.take());
        out.ry = p.ry.or(out.ry.take());
        out.s = p.s.or(out.s.take());
        out.rcond = p.rcond;
        out.iwarn = out.iwarn.max(p.iwarn);
    };
    match meth {
        Ib01bdMeth::Moesp | Ib01bdMeth::N4sid => {
            let mt = if meth == Ib01bdMeth::Moesp { Meth::Moesp } else { Meth::N4sid };
            let p = ib01pd(mt, job, withco, nobr, n, m, l, nsmpl, r.as_mut(), a.as_mut(), c.as_mut(), tol)?;
            take(p, &mut out);
        }
        Ib01bdMeth::Combined => {
            if withc {
                let p = ib01pd(Meth::Moesp, Ib01pdJob::C, withco && !withal, nobr, n, m, l, nsmpl, r.as_mut(), a.as_mut(), c.as_mut(), tol)?;
                take(p, &mut out);
            }
            if withb {
                let jobbd = if withal { Ib01pdJob::D } else { job };
                let p = ib01pd(Meth::N4sid, jobbd, withco, nobr, n, m, l, nsmpl, r.as_mut(), a.as_mut(), c.as_mut(), tol)?;
                take(p, &mut out);
            }
        }
    }

    if withk {
        if out.iwarn == 5 {
            out.k = Some(Mat::zeros(n, l));
            out.kalman_rcond = Some([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
        } else {
            let q = out.q.as_ref().expect("covariances computed");
            let ry = out.ry.as_ref().expect("covariances computed");
            let s = out.s.as_ref().expect("covariances computed");
            let upper = |x: &Mat<f64>| Mat::from_fn(x.nrows(), x.ncols(), |i, j| if i <= j { x[(i, j)] } else { 0.0 });
            let info3 = || Error::Computation { info: 3, reason: "the matrix Ry is singular" };
            // Dual (filter) Riccati data: A', C', Q, Ry, S.
            let mut at = a.as_ref().transpose().to_owned();
            let mut ct = c.as_ref().transpose().to_owned();
            let mut qw = upper(q);
            let mut rw = upper(ry);
            let mut sw = s.clone();
            let mut g = Mat::<f64>::zeros(n, n);
            let mut ipiv = vec![0isize; l];
            let mt = sb02mt(true, true, Sb02mtFact::NotFactored, Uplo::Upper, at.as_mut(), ct.as_mut(), qw.as_mut(), rw.as_mut(), sw.as_mut(), &mut ipiv, g.as_mut())
                .map_err(|e| match e {
                    Error::Computation { .. } => info3(),
                    e => e,
                })?;
            let rcondr = mt.rcond.unwrap_or(1.0);
            let mut t = Mat::<f64>::zeros(n, n);
            let mut v = Mat::<f64>::zeros(n, n);
            let mut x = Mat::<f64>::zeros(n, n);
            let rd = sb02rd(
                Sb02rdJob::All,
                Dico::Discrete,
                Hinv::Direct,
                Trans::No,
                Uplo::Upper,
                Scal::General,
                Sort::Unstable,
                Sb02qdFact::NotFactored,
                Sb02qdLyapun::Reduced,
                at.as_ref(),
                t.as_mut(),
                v.as_mut(),
                g.as_mut(),
                qw.as_mut(),
                x.as_mut(),
            )
            .map_err(|e| match e {
                Error::Computation { info, .. } if info < 7 => Error::Computation { info: info + 3, reason: "the Riccati equation solver SB02RD failed" },
                e => e,
            })?;
            let at = a.as_ref().transpose().to_owned();
            let ct = c.as_ref().transpose().to_owned();
            let rw = upper(ry);
            let nd = sb02nd(Dico::Discrete, RFact::NotFactored, Uplo::Upper, at.as_ref(), ct.as_ref(), rw.as_ref(), &[], Some(s.as_ref()), x.as_mut(), 0.0)
                .map_err(|e| match e {
                    Error::Computation { info, .. } if info <= l as i32 + 1 => info3(),
                    Error::Computation { .. } => Error::Computation { info: 10, reason: "the eigenvalues of X did not converge" },
                    e => e,
                })?;
            out.k = Some(nd.f.transpose().to_owned());
            out.kalman_rcond = Some([
                rd.rcondu.unwrap_or(1.0),
                rd.pivotu.unwrap_or(1.0),
                rd.rconda.unwrap_or(1.0),
                rd.pivota.unwrap_or(1.0),
                rcondr,
                nd.rcond,
                rd.rcond.unwrap_or(1.0),
                rd.ferr.unwrap_or(0.0),
            ]);
        }
    }
    Ok(out)
}
