//! SB02RD: continuous- or discrete-time algebraic Riccati equation solved
//! by the Schur vector method, with condition and error estimates (SSS-SB02RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlascl;
use crate::la::dgees::dgees;
use crate::la::dgesv::dgesv;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::la::dlaqge::Equed;
use crate::la::dtrsen::dtrsen;
use crate::la::level3::dgemm;
use crate::m::ma02::ma02ed;
use crate::m::mb01::mb01ru;
use crate::m::mb02::{mb02pd, Fact};
use crate::s::sb02::{
    sb02mr, sb02ms, sb02mv, sb02mw, sb02qd, sb02qd_sym, sb02ru, sb02sd, Hinv, Sb02qdFact, Sb02qdJob, Sb02qdLyapun, Scal, Sort,
};
use crate::types::{Dico, Part, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Computation requested from SB02RD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb02rdJob {
    /// 'X': solution only.
    Solution,
    /// 'C': reciprocal condition number only (X given).
    Rcond,
    /// 'E': error bound only (X given).
    Ferr,
    /// 'A': solution, condition number and error bound.
    All,
}

/// Results of [`sb02rd`].
#[derive(Debug, Clone)]
pub struct Sb02rd {
    /// SEP: for `Rcond`/`All` the estimated sep(op(Ac),-op(Ac)') or
    /// sepd(op(Ac),op(Ac)') (`None` if X = 0); for `Solution` the scaling
    /// factor of U21 (1 without scaling).
    pub sep: Option<f64>,
    /// Reciprocal condition number (`Rcond`/`All`).
    pub rcond: Option<f64>,
    /// Forward error bound (`Ferr`/`All`).
    pub ferr: Option<f64>,
    /// `Solution`/`All`: real parts of the 2N eigenvalues of S.
    pub wr: Vec<f64>,
    /// `Solution`/`All`: imaginary parts of the 2N eigenvalues of S.
    pub wi: Vec<f64>,
    /// `Solution`/`All`: ordered real Schur form of H (S21 = 0).
    pub s: Mat<f64>,
    /// `Solution`/`All`: orthogonal U with H = U S U'.
    pub u: Mat<f64>,
    /// `Solution`/`All`: RCONDU, reciprocal condition of the system for X.
    pub rcondu: Option<f64>,
    /// `Solution`/`All`: reciprocal pivot growth of that system.
    pub pivotu: Option<f64>,
    /// Discrete `Solution`/`All`: RCONDA, reciprocal condition of A.
    pub rconda: Option<f64>,
    /// Discrete `Solution`/`All`: reciprocal pivot growth factor for A.
    pub pivota: Option<f64>,
    /// Fortran INFO = 7: perturbed values were used in the Lyapunov solvers.
    pub perturbed: bool,
}

fn comp(info: i32, reason: &'static str) -> Error {
    Error::Computation { info, reason }
}

/// Purpose: SB02RD: solve `Q + op(A)'X + X op(A) - XGX = 0` (continuous)
/// or `X = op(A)'X op(A) - op(A)'X G inv(I + XG) X op(A)... + Q` (discrete,
/// G = B inv(R) B') by the Schur vector method, and/or estimate its
/// conditioning and error bound with SB02QD / SB02SD.
///
/// `t`, `v` (N-by-N, Schur factors of Ac) are inputs for
/// `Sb02qdFact::Factored` and outputs for `NotFactored` (not used for
/// `Solution`); `x` is an input for `Rcond`/`Ferr` and the output otherwise.
/// Only the `uplo` triangles of `g`, `q` are read; for discrete `Solution`
/// or for `Reduced` estimation they are fully stored on exit. `hinv` is used
/// only for discrete `Solution`/`All`, `scal`/`sort` only for
/// `Solution`/`All`, `fact`/`lyapun` not for `Solution`.
///
/// Errors (`Computation { info }`): 1 A singular (discrete), 2 QR algorithm
/// failed on H, 3 reordering failed, 4 fewer than N stable eigenvalues,
/// 5 the system for X is singular, 6 Schur reduction of Ac failed.
/// Rationale: same steps as the Fortran: SB02RU, scaling by the square roots
/// of the norms of Q and G, DGEES sorted (DGEES + DTRSEN), MB02PD with
/// equilibration for X U11 = U21, then SB02QD/SB02SD. With `Reduced`, the
/// in-place MB01RU transformations work on copies; `g`, `q`, `x` are restored
/// exactly (the Fortran restores X with op = TRANA, which re-applies V'.V
/// when TRANA = 'T').
/// Assumptions: H has N stable eigenvalues for the solution part.
/// Constraints: no workspace arguments; U is returned unequilibrated as read
/// before the solve; INFO = 7 is `perturbed`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb02rd(
    job: Sb02rdJob,
    dico: Dico,
    hinv: Hinv,
    trana: Trans,
    uplo: Uplo,
    scal: Scal,
    sort: Sort,
    fact: Sb02qdFact,
    lyapun: Sb02qdLyapun,
    a: MatRef<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
    mut g: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut x: MatMut<'_, f64>,
) -> Result<Sb02rd> {
    let n = g.nrows();
    let jobx = job == Sb02rdJob::Solution;
    let joba = job == Sb02rdJob::All;
    let jbxa = jobx || joba;
    let discr = dico == Dico::Discrete;
    let nofact = fact == Sb02qdFact::NotFactored;
    let update = lyapun == Sb02qdLyapun::Original;
    if (jbxa || nofact || update) && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if !jobx && (t.nrows() != n || t.ncols() != n) {
        return Err(Error::IllegalArgument("T"));
    }
    if !jobx && (v.nrows() != n || v.ncols() != n) {
        return Err(Error::IllegalArgument("V"));
    }
    if g.ncols() != n {
        return Err(Error::IllegalArgument("G"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    if x.nrows() != n || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    let n2 = 2 * n;
    let mut out = Sb02rd {
        sep: None,
        rcond: None,
        ferr: None,
        wr: vec![],
        wi: vec![],
        s: Mat::zeros(0, 0),
        u: Mat::zeros(0, 0),
        rcondu: None,
        pivotu: None,
        rconda: None,
        pivota: None,
        perturbed: false,
    };
    if n == 0 {
        if jobx {
            out.sep = Some(1.0);
        }
        if matches!(job, Sb02rdJob::Rcond | Sb02rdJob::All) {
            out.rcond = Some(1.0);
        }
        if matches!(job, Sb02rdJob::Ferr | Sb02rdJob::All) {
            out.ferr = Some(0.0);
        }
        if jbxa {
            out.rcondu = Some(1.0);
            out.pivotu = Some(1.0);
            if discr {
                out.rconda = Some(1.0);
                out.pivota = Some(1.0);
            }
        }
        return Ok(out);
    }

    if jbxa {
        let h = sb02ru(dico, hinv, trana, uplo, a, g.as_ref(), q.as_ref())
            .map_err(|_| comp(1, "A is (numerically) singular"))?;
        let mut s = h.s;
        out.rconda = h.rcond;
        out.pivota = h.pivotg;
        if discr {
            // SB02RU stores G and Q fully in the Fortran.
            ma02ed(uplo, g.as_mut())?;
            ma02ed(uplo, q.as_mut())?;
        }
        let (mut qnorm, mut gnorm) = (0.0, 0.0);
        let lscl = if scal == Scal::General {
            qnorm = dlansy(Norm::One, uplo, q.as_ref()).sqrt();
            gnorm = dlansy(Norm::One, uplo, g.as_ref()).sqrt();
            qnorm > gnorm && gnorm > 0.0
        } else {
            false
        };
        if lscl {
            dlascl(Part::Full, qnorm, gnorm, s.as_mut().submatrix_mut(n, 0, n, n))?;
            dlascl(Part::Full, gnorm, qnorm, s.as_mut().submatrix_mut(0, n, n, n))?;
        }
        let mut u = Mat::<f64>::zeros(n2, n2);
        let (mut wr, mut wi) = (vec![0.0; n2], vec![0.0; n2]);
        dgees(s.as_mut(), u.as_mut(), &mut wr, &mut wi).map_err(|_| comp(2, "QR algorithm failed on H"))?;
        let sel: fn(f64, f64) -> bool = match (discr, sort) {
            (false, Sort::Stable) => sb02mv,
            (false, Sort::Unstable) => sb02mr,
            (true, Sort::Stable) => sb02mw,
            (true, Sort::Unstable) => sb02ms,
        };
        let select: Vec<bool> = (0..n2).map(|k| sel(wr[k], wi[k])).collect();
        dtrsen(s.as_mut(), Some(u.as_mut()), &select, &mut wr, &mut wi)
            .map_err(|_| comp(3, "Schur form of H cannot be ordered"))?;
        let nrot = (0..n2).filter(|&k| sel(wr[k], wi[k])).count();
        if discr && hinv == Hinv::Direct {
            for k in 0..n {
                wr.swap(k, n + k);
                wi.swap(k, n + k);
            }
        }
        if nrot != n {
            return Err(comp(4, "H has less than N stable eigenvalues"));
        }
        // X U11 = U21, i.e. U11' X' = U21'.
        let mut u11 = u.as_ref().submatrix(0, 0, n, n).to_owned();
        let mut b = u.as_ref().submatrix(n, 0, n, n).transpose().to_owned();
        let mut af = Mat::<f64>::zeros(n, n);
        let mut ip = vec![0usize; n];
        let mut equed = Equed::None;
        let (mut r, mut c) = (vec![0.0; n], vec![0.0; n]);
        let res = mb02pd(Fact::Equilibrate, Trans::Yes, u11.as_mut(), af.as_mut(), &mut ip, &mut equed, &mut r, &mut c, b.as_mut())
            .map_err(|_| comp(5, "system for X is singular"))?;
        if res.ill_conditioned {
            return Err(comp(5, "system for X is singular to working precision"));
        }
        out.rcondu = res.rcond;
        out.pivotu = res.rpvgrw;
        let mut xs = res.x;
        for i in 0..n {
            for j in i + 1..n {
                let m = (xs[(j, i)] + xs[(i, j)]) * 0.5;
                xs[(j, i)] = m;
                xs[(i, j)] = m;
            }
        }
        if lscl {
            dlascl(Part::Full, gnorm, qnorm, xs.as_mut())?;
        }
        x.copy_from(&xs);
        s.as_mut().submatrix_mut(n, 0, n, n).fill(0.0);
        if jobx {
            out.sep = Some(if lscl { qnorm / gnorm } else { 1.0 });
        }
        out.wr = wr;
        out.wi = wi;
        out.s = s;
        out.u = u;
    }

    if !jobx {
        let mut lofact = fact;
        if nofact && !update {
            // Ac and its Schur factorization.
            let gs = sb02qd_sym(uplo, g.as_ref())?;
            if discr {
                let mut ig = Mat::<f64>::identity(n, n);
                dgemm(Trans::No, Trans::No, 1.0, gs.as_ref(), x.as_ref(), 1.0, ig.as_mut());
                if trana == Trans::No {
                    t.copy_from(a);
                    dgesv(ig.as_mut(), t.as_mut()).map_err(|_| comp(6, "I + G*X is singular"))?;
                } else {
                    t.copy_from(a.transpose());
                    dgesv(ig.as_mut(), t.as_mut()).map_err(|_| comp(6, "I + G*X is singular"))?;
                    let tt = t.as_ref().transpose().to_owned();
                    t.copy_from(&tt);
                }
            } else {
                t.copy_from(a);
                if trana == Trans::No {
                    dgemm(Trans::No, Trans::No, -1.0, gs.as_ref(), x.as_ref(), 1.0, t.as_mut());
                } else {
                    dgemm(Trans::No, Trans::No, -1.0, x.as_ref(), gs.as_ref(), 1.0, t.as_mut());
                }
            }
            let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
            dgees(t.as_mut(), v.as_mut(), &mut wr, &mut wi).map_err(|_| comp(6, "QR algorithm failed on Ac"))?;
            lofact = Sb02qdFact::Factored;
        }
        // Reduced equations: G, Q, X transformed with V (on copies).
        let (gw, qw, xw) = if update {
            (g.as_ref().to_owned(), q.as_ref().to_owned(), x.as_ref().to_owned())
        } else {
            let tr = |m: MatRef<'_, f64>| -> Result<Mat<f64>> {
                let mut r = Mat::<f64>::zeros(n, n);
                mb01ru(uplo, Trans::Yes, 0.0, 1.0, r.as_mut(), v.as_ref(), m)?;
                ma02ed(uplo, r.as_mut())?;
                Ok(r)
            };
            (tr(g.as_ref())?, tr(q.as_ref())?, tr(x.as_ref())?)
        };
        let jobs = match job {
            Sb02rdJob::Rcond => Sb02qdJob::Rcond,
            Sb02rdJob::Ferr => Sb02qdJob::Ferr,
            _ => Sb02qdJob::Both,
        };
        let est = if discr {
            sb02sd(jobs, lofact, trana, uplo, lyapun, a, t.as_mut(), v.as_mut(), gw.as_ref(), qw.as_ref(), xw.as_ref())
        } else {
            sb02qd(jobs, lofact, trana, uplo, lyapun, a, t.as_mut(), v.as_mut(), gw.as_ref(), qw.as_ref(), xw.as_ref())
        }
        .map_err(|e| match e {
            Error::Computation { .. } => comp(6, "QR algorithm failed on Ac"),
            e => e,
        })?;
        out.sep = est.sep;
        out.rcond = est.rcond;
        out.ferr = est.ferr;
        out.perturbed = est.perturbed;
        if !update {
            // The Fortran leaves G, Q (and X for JOB = 'C'/'E') fully stored.
            ma02ed(uplo, g.as_mut())?;
            ma02ed(uplo, q.as_mut())?;
            if !joba {
                ma02ed(uplo, x.as_mut())?;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn continuous_all_modes() {
        let a = mat![[0.0, 1.0], [0.0, 0.0]];
        let e = mat![[2.0, 1.0], [1.0, 2.0]];
        for lyapun in [Sb02qdLyapun::Original, Sb02qdLyapun::Reduced] {
            let mut q = mat![[1.0, 0.0], [0.0, 2.0]];
            let mut g = mat![[0.0, 0.0], [0.0, 1.0]];
            let (mut t, mut v, mut x) = (Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 2));
            let r = sb02rd(
                Sb02rdJob::All, Dico::Continuous, Hinv::Direct, Trans::No, Uplo::Upper, Scal::None, Sort::Stable,
                Sb02qdFact::NotFactored, lyapun, a.as_ref(), t.as_mut(), v.as_mut(), g.as_mut(), q.as_mut(), x.as_mut(),
            )
            .unwrap();
            assert!((&x - &e).norm_max() < 1e-10);
            assert!((r.sep.unwrap() - 0.4).abs() < 5e-5 && (r.rcond.unwrap() - 0.1333).abs() < 5e-5);
            assert!(r.ferr.unwrap() < 1e-10);
        }
    }
}
