//! SB03TD: solve the continuous-time Lyapunov equation
//! `op(A)'*X + X*op(A) = scale*C` with condition and error estimates (SSS-SB03TD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03mx::sb03mx;
use super::sb03my::sb03my;
use super::sb03qd::{sb03qd, Sb03qd, Sb03qdFact, Sb03qdJob, Sb03qdLyapun};
use super::sb03qy::{sb03qy, Sb03qyJob};
use super::sb03sd::sb03sd;
use super::sb03sy::sb03sy;
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::m::ma02::ma02ed;
use crate::m::mb01::mb01ru;
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Computation requested from SB03TD / SB03UD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03tdJob {
    /// 'X': the solution only.
    Solution,
    /// 'S': the separation only.
    Separation,
    /// 'C': the reciprocal condition number only (`x` is input).
    Rcond,
    /// 'E': the error bound only (`x` is input).
    Ferr,
    /// 'A': solution, separation, reciprocal condition number and error bound.
    All,
}

/// Outputs of [`sb03td`] and [`super::sb03ud`]. A value is `None` when not computed.
#[derive(Debug, Clone, PartialEq)]
pub struct Sb03td {
    /// Scale factor: computed for JOB = 'X'/'A', the input value otherwise.
    pub scale: f64,
    /// Estimated separation (SEP, or SEPD for SB03UD).
    pub sep: Option<f64>,
    /// Estimated reciprocal condition number.
    pub rcond: Option<f64>,
    /// Estimated forward error bound.
    pub ferr: Option<f64>,
    /// Eigenvalues of `A` (FACT = 'N' only, else empty).
    pub wr: Vec<f64>,
    pub wi: Vec<f64>,
    /// Fortran INFO = N+1 on exit (see [`sb03td`] for when it is kept).
    pub perturbed: bool,
}

/// Shared body of SB03TD (`discrete = false`) and SB03UD (`discrete = true`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb03td_impl(
    discrete: bool,
    job: Sb03tdJob,
    fact: Sb03qdFact,
    trana: Trans,
    uplo: Uplo,
    lyapun: Sb03qdLyapun,
    scale: f64,
    a: MatRef<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    c: MatRef<'_, f64>,
    mut x: MatMut<'_, f64>,
) -> Result<Sb03td> {
    let n = t.nrows();
    let jobx = job == Sb03tdJob::Solution;
    let jobs = job == Sb03tdJob::Separation;
    let jobce = matches!(job, Sb03tdJob::Rcond | Sb03tdJob::Ferr);
    let nofact = fact == Sb03qdFact::NotFactored;
    let update = lyapun == Sb03qdLyapun::Original;
    if jobce && !(0.0..=1.0).contains(&scale) {
        return Err(Error::IllegalArgument("SCALE"));
    }
    if ((update && !jobx) || nofact) && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if update && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    if !jobs && (c.nrows() != n || c.ncols() != n) {
        return Err(Error::IllegalArgument("C"));
    }
    if !jobs && (x.nrows() != n || x.ncols() != n) {
        return Err(Error::IllegalArgument("X"));
    }
    let mut res = Sb03td { scale, sep: None, rcond: None, ferr: None, wr: vec![], wi: vec![], perturbed: false };
    let all = job == Sb03tdJob::All;
    if n == 0 {
        if jobx || all {
            res.scale = 1.0;
        }
        if job == Sb03tdJob::Rcond || all {
            res.rcond = Some(1.0);
        }
        if job == Sb03tdJob::Ferr || all {
            res.ferr = Some(0.0);
        }
        return Ok(res);
    }
    if nofact {
        t.copy_from(a);
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        if update {
            dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi)?;
        } else {
            let mut vs = Mat::<f64>::zeros(n, n);
            dgees(t.as_mut(), vs.as_mut(), &mut wr, &mut wi)?;
        }
        res.wr = wr;
        res.wi = wi;
    }
    if jobx || all {
        let tri = |i: usize, j: usize| if uplo == Uplo::Upper { i <= j } else { i >= j };
        for j in 0..n {
            for i in 0..n {
                if tri(i, j) {
                    x[(i, j)] = c[(i, j)];
                }
            }
        }
        // The Fortran calls MB01RU with R = X aliased and halves the diagonal
        // afterwards; without aliasing the result needs no correction.
        if update {
            let x0 = x.to_owned();
            mb01ru(uplo, Trans::Yes, 0.0, 1.0, x.as_mut(), u.as_ref(), x0.as_ref())?;
        }
        ma02ed(uplo, x.as_mut())?;
        let (s, p) = if discrete {
            let r = sb03mx(trana, t.as_ref(), x.as_mut())?;
            (r.scale, r.perturbed)
        } else {
            sb03my(trana, t.as_ref(), x.as_mut())?
        };
        res.scale = s;
        // The Fortran INFO = N+1 is overwritten by the MB01RU back transform.
        res.perturbed = p && !update;
        if update {
            let x0 = x.to_owned();
            mb01ru(uplo, Trans::No, 0.0, 1.0, x.as_mut(), u.as_ref(), x0.as_ref())?;
            ma02ed(uplo, x.as_mut())?;
        }
    }
    let uo = if update { Some(u.as_ref()) } else { None };
    if jobs {
        let empty = Mat::<f64>::zeros(0, 0);
        let q = if discrete {
            sb03sy(Sb03qyJob::Sep, trana, t.as_ref(), uo, empty.as_ref())?
        } else {
            sb03qy(Sb03qyJob::Sep, trana, t.as_ref(), uo, empty.as_ref())?
        };
        res.sep = q.sep;
        res.perturbed = q.perturbed;
    } else if !jobx {
        let jobl = match job {
            Sb03tdJob::Rcond => Sb03qdJob::Rcond,
            Sb03tdJob::Ferr => Sb03qdJob::Ferr,
            _ => Sb03qdJob::Both,
        };
        let scl = res.scale;
        let q: Sb03qd = if discrete {
            sb03sd(jobl, Sb03qdFact::Factored, trana, uplo, lyapun, scl, a, t.as_mut(), u.as_mut(), c, x.as_mut())?
        } else {
            sb03qd(jobl, Sb03qdFact::Factored, trana, uplo, lyapun, scl, a, t.as_mut(), u.as_mut(), c, x.as_ref())?
        };
        res.sep = q.sep;
        res.rcond = q.rcond;
        res.ferr = q.ferr;
        res.perturbed = q.perturbed;
    }
    Ok(res)
}

/// SB03TD: solve `op(A)'*X + X*op(A) = scale*C` (`C`, `X` symmetric, the
/// `uplo` triangle of `c` used) and/or estimate the separation, reciprocal
/// condition number and forward error bound. With `NotFactored`, `t` receives
/// the real Schur form of `a` (and `u` its vectors for `Original`); with
/// `Factored`, `t` (and `u` for `Original`) must hold it. `x` is output for
/// JOB = 'X'/'A' (fully stored) and input for 'C'/'E'; `c`, `x` are not
/// referenced (any shape) for 'S'. `scale` is read only for 'C'/'E'.
///
/// Errors: `Computation { info: i }`, `1 <= i <= N`, when DGEES fails.
/// `perturbed` follows the Fortran INFO = N+1: for JOB = 'X' it is reported
/// only with `Reduced` (the Fortran MB01RU call clears it otherwise); for the
/// other jobs it is the INFO of the last estimator (SB03QY or SB03QD).
///
/// Purpose: expert driver for the continuous-time Lyapunov equation.
/// Rationale: Same steps as the Fortran: DGEES, `U'CU` by MB01RU, SB03MY,
/// back transform, then SB03QY or SB03QD with FACT = 'F'.
/// Assumptions: for `Factored`, `t` is in Schur canonical form.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb03td(
    job: Sb03tdJob,
    fact: Sb03qdFact,
    trana: Trans,
    uplo: Uplo,
    lyapun: Sb03qdLyapun,
    scale: f64,
    a: MatRef<'_, f64>,
    t: MatMut<'_, f64>,
    u: MatMut<'_, f64>,
    c: MatRef<'_, f64>,
    x: MatMut<'_, f64>,
) -> Result<Sb03td> {
    sb03td_impl(false, job, fact, trana, uplo, lyapun, scale, a, t, u, c, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residual() {
        let a = mat![[-3.0, 1.0, 1.0], [1.0, -3.0, 0.0], [0.0, 0.0, -3.0]];
        let c = mat![[25.0, 24.0, 15.0], [24.0, 32.0, 8.0], [15.0, 8.0, 40.0]];
        for tr in [Trans::No, Trans::Yes] {
            let (mut t, mut u, mut x) = (Mat::<f64>::zeros(3, 3), Mat::<f64>::zeros(3, 3), Mat::<f64>::zeros(3, 3));
            let r = sb03td(Sb03tdJob::All, Sb03qdFact::NotFactored, tr, Uplo::Upper, Sb03qdLyapun::Original, 0.0,
                a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_mut()).unwrap();
            let op = if tr == Trans::Yes { a.transpose().to_owned() } else { a.clone() };
            let rr: Mat<f64> = op.transpose() * &x + &x * &op - &c * r.scale;
            assert!(rr.norm_max() < 1e-12);
            assert!(r.sep.unwrap() > 0.0 && r.rcond.unwrap() > 0.0);
        }
    }
}
