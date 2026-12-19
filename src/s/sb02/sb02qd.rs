//! SB02QD: condition and forward error estimates for the continuous-time
//! algebraic Riccati equation (SSS-SB02QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dlacon::dlacon;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::level3::{dgemm, dsyr2k};
use crate::m::ma02::ma02ed;
use crate::m::mb01::{mb01ru, mb01ud};
use crate::s::sb03::{sb03my, sb03qx, sb03qy, Sb03qyJob};
use crate::types::{Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Computation requested from SB02QD / SB02SD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb02qdJob {
    /// 'C': reciprocal condition number only.
    Rcond,
    /// 'E': error bound only.
    Ferr,
    /// 'B': both.
    Both,
}

/// Whether the Schur factorization of `Ac` is supplied (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb02qdFact {
    /// 'F': `t` (and `u` for `Original`) hold the Schur factors of `Ac`.
    Factored,
    /// 'N': compute them; `t` (and `u` for `Original`) are overwritten.
    NotFactored,
}

/// Which Lyapunov equations the estimator solves (Fortran LYAPUN).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb02qdLyapun {
    /// 'O': original equations, transformed with `U`.
    Original,
    /// 'R': reduced equations in `T` only; `u` is not referenced.
    Reduced,
}

/// Outputs of [`sb02qd`] and [`super::sb02sd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb02qdResult {
    /// Estimated separation (SEP, or SEPD for SB02SD); `None` when not
    /// computed (JOB = 'E', N = 0, X = 0).
    pub sep: Option<f64>,
    /// Reciprocal condition number estimate (JOB = 'C' or 'B').
    pub rcond: Option<f64>,
    /// Forward error bound (JOB = 'E' or 'B').
    pub ferr: Option<f64>,
    /// Fortran INFO = N+1 as left by the last Lyapunov estimator called.
    pub perturbed: bool,
}

/// Dense symmetric matrix from the `uplo` triangle of `a`.
pub(crate) fn sb02qd_sym(uplo: Uplo, a: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let mut s = a.to_owned();
    ma02ed(uplo, s.as_mut())?;
    Ok(s)
}

/// DLANHS('1-norm') of the upper Hessenberg part of `t`.
pub(crate) fn sb02qd_lanhs1(t: MatRef<'_, f64>) -> f64 {
    let n = t.nrows();
    (0..n).map(|j| (0..n.min(j + 2)).map(|i| t[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max)
}

/// Common argument checks of SB02QD / SB02SD; returns `n`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb02qd_check(
    fact: Sb02qdFact,
    lyapun: Sb02qdLyapun,
    a: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
) -> Result<usize> {
    let n = t.nrows();
    let update = lyapun == Sb02qdLyapun::Original;
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if (update || fact == Sb02qdFact::NotFactored) && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if update && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    if g.nrows() != n || g.ncols() != n {
        return Err(Error::IllegalArgument("G"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    if x.nrows() != n || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    Ok(n)
}

/// Reciprocal condition number from the norm estimates (shared formula).
pub(crate) fn sb02qd_rcond(sep: f64, xnorm: f64, anorm: f64, gnorm: f64, qnorm: f64, thnorm: f64, pinorm: f64) -> f64 {
    let tmax = sep.max(xnorm).max(anorm).max(gnorm);
    let (temp, denom) = if tmax <= 1.0 {
        (sep * xnorm, qnorm + (sep * anorm) * thnorm + (sep * gnorm) * pinorm)
    } else {
        (
            (sep / tmax) * (xnorm / tmax),
            ((1.0 / tmax) * (qnorm / tmax))
                + ((sep / tmax) * (anorm / tmax)) * thnorm
                + ((sep / tmax) * (gnorm / tmax)) * pinorm,
        )
    };
    if temp >= denom {
        1.0
    } else {
        temp / denom
    }
}

/// `est / scale` guarded against overflow, as the PINORM computation.
pub(crate) fn sb02qd_ratio(est: f64, scale: f64) -> f64 {
    if est < scale {
        est / scale
    } else {
        let bignum = 1.0 / dlamch(Mach::SafeMin);
        if est < scale * bignum {
            est / scale
        } else {
            bignum
        }
    }
}

/// Uplo of the larger 1-norm triangle of `w` (ties: Upper).
pub(crate) fn sb02qd_loup(w: MatRef<'_, f64>) -> Uplo {
    if dlansy(Norm::One, Uplo::Upper, w) >= dlansy(Norm::One, Uplo::Lower, w) {
        Uplo::Upper
    } else {
        Uplo::Lower
    }
}

/// `w := beta-free op(A)*W*op(A)'` on the `uplo` triangle, `W` read from `w`.
pub(crate) fn sb02qd_congr(uplo: Uplo, trans: Trans, a: MatRef<'_, f64>, mut w: MatMut<'_, f64>) -> Result<()> {
    let x = w.to_owned();
    mb01ru(uplo, trans, 0.0, 1.0, w.as_mut(), a, x.as_ref())
}

/// Add the transpose of the `uplo` triangle in `r` to itself (`R + R'` on
/// that triangle, the Fortran DAXPY symmetrization) and then add `add`.
pub(crate) fn sb02qd_symsum(uplo: Uplo, mut r: MatMut<'_, f64>, add: MatRef<'_, f64>) {
    let n = r.nrows();
    for j in 0..n {
        let rows = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
        for i in rows.clone() {
            let v = r[(j, i)];
            r[(i, j)] += v;
        }
        for i in rows {
            r[(i, j)] += add[(i, j)];
        }
    }
}

/// SB02QD: estimate the reciprocal condition number and/or a forward error
/// bound for the solution `X` of the continuous-time Riccati equation
/// `op(A)'*X + X*op(A) + Q - X*G*X = 0`, with `Ac = A - G*X` (`Trans::No`)
/// or `A - X*G` (`Trans::Yes`). Only the `uplo` triangles of `g` and `q` are
/// read; `x` is read in full. `t`/`u` are the Schur factors of `Ac`
/// (inputs for `Factored`, outputs for `NotFactored`); `u` is only used
/// for `Sb02qdLyapun::Original` and `a` is not read for `Factored` with
/// `Reduced`.
///
/// Errors: `Computation { info: i }`, `1 <= i <= N`, when DGEES fails.
///
/// Purpose: condition and accuracy estimation for continuous-time Riccati solvers.
/// Rationale: Same steps as the Fortran: Ac, DGEES, SB03QY for sep and
/// norm(Theta), a DLACON loop (as a callback) for norm(Pi), the residual
/// with rounding terms, and SB03QX for the error bound. In-place MB01RU
/// calls become calls on a copy, which give the same triangle without the
/// diagonal halving.
/// Assumptions: `t` is in Schur canonical form and `u` orthogonal when supplied.
/// Constraints: no workspace arguments; INFO = N+1 is `perturbed`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb02qd(
    job: Sb02qdJob,
    fact: Sb02qdFact,
    trana: Trans,
    uplo: Uplo,
    lyapun: Sb02qdLyapun,
    a: MatRef<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    g: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
) -> Result<Sb02qdResult> {
    let n = sb02qd_check(fact, lyapun, a, t.as_ref(), u.as_ref(), g, q, x)?;
    let jobc = job == Sb02qdJob::Rcond;
    let jobe = job == Sb02qdJob::Ferr;
    let nofact = fact == Sb02qdFact::NotFactored;
    let update = lyapun == Sb02qdLyapun::Original;
    let needac = update && !jobc;
    let mut res = Sb02qdResult { sep: None, rcond: None, ferr: None, perturbed: false };
    if n == 0 {
        if !jobe {
            res.rcond = Some(1.0);
        }
        if !jobc {
            res.ferr = Some(0.0);
        }
        return Ok(res);
    }
    let xnorm = dlansy(Norm::One, uplo, x);
    if xnorm == 0.0 {
        if !jobe {
            res.rcond = Some(0.0);
        }
        if !jobc {
            res.ferr = Some(0.0);
        }
        return Ok(res);
    }
    let gs = sb02qd_sym(uplo, g)?;
    let mut ac = Mat::<f64>::zeros(n, n);
    if needac || nofact {
        ac.copy_from(a);
        if trana == Trans::No {
            dgemm(Trans::No, Trans::No, -1.0, gs.as_ref(), x, 1.0, ac.as_mut());
        } else {
            dgemm(Trans::No, Trans::No, -1.0, x, gs.as_ref(), 1.0, ac.as_mut());
        }
        if nofact {
            t.copy_from(&ac);
        }
    }
    if nofact {
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        if update {
            dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi)?;
        } else {
            let mut vs = Mat::<f64>::zeros(n, n);
            dgees(t.as_mut(), vs.as_mut(), &mut wr, &mut wi)?;
        }
    }
    let t = t.as_ref();
    let uo = if update { Some(u.as_ref()) } else { None };
    let tranat = if trana == Trans::No { Trans::Yes } else { Trans::No };

    if !jobe {
        let qy = sb03qy(Sb03qyJob::Both, trana, t, uo, x)?;
        res.perturbed = qy.perturbed;
        let sep = qy.sep.unwrap_or(0.0);
        res.sep = Some(sep);
        if sep == 0.0 {
            res.rcond = Some(0.0);
            if job == Sb02qdJob::Both {
                res.ferr = Some(1.0);
            }
            return Ok(res);
        }
        let thnorm = qy.thnorm.unwrap_or(0.0);
        // Estimate norm(Pi) with DLACON; `kase2` is Fortran KASE = 2.
        let mut scale = 1.0;
        let mut err: Option<Error> = None;
        let est = dlacon(n * n, |v, kase2| {
            let mut w = MatMut::from_column_major_slice_mut(v, n, n);
            let step = (|| -> Result<()> {
                let loup = sb02qd_loup(w.as_ref());
                // RHS = X*W*X.
                sb02qd_congr(loup, Trans::No, x, w.as_mut())?;
                if let Some(u) = uo {
                    sb02qd_congr(loup, Trans::Yes, u, w.as_mut())?;
                }
                ma02ed(loup, w.as_mut())?;
                let (s, _) = sb03my(if kase2 { tranat } else { trana }, t, w.as_mut())?;
                scale = s;
                if let Some(u) = uo {
                    sb02qd_congr(loup, Trans::No, u, w.as_mut())?;
                    ma02ed(loup, w.as_mut())?;
                }
                Ok(())
            })();
            if let Err(e) = step {
                err.get_or_insert(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        let pinorm = sb02qd_ratio(est, scale);
        let anorm = if update { dlange(Norm::One, a) } else { sb02qd_lanhs1(t) };
        let qnorm = dlansy(Norm::One, uplo, q);
        let gnorm = dlansy(Norm::One, uplo, g);
        res.rcond = Some(sb02qd_rcond(sep, xnorm, anorm, gnorm, qnorm, thnorm, pinorm));
    }

    if !jobc {
        // Triangle of the residual R.
        let mut r = Mat::<f64>::zeros(n, n);
        let sig;
        if update {
            crate::la::aux::dlacpy(uplo_part(uplo), q, r.as_mut());
            dsyr2k(uplo, tranat, 1.0, a, x, 1.0, r.as_mut());
            sig = -1.0;
        } else {
            mb01ud(Side::Right, trana, 1.0, t, x, r.as_mut())?;
            sb02qd_symsum(uplo, r.as_mut(), q);
            sig = 1.0;
        }
        mb01ru(uplo, tranat, 1.0, sig, r.as_mut(), x, g)?;

        let eps = dlamch(Mach::Eps);
        let epsn = eps * (n + 4) as f64;
        let temp = eps * 4.0;
        let xabs = Mat::from_fn(n, n, |i, j| x[(i, j)].abs());
        for j in 0..n {
            let rows = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
            for i in rows {
                r[(i, j)] = temp * q[(i, j)].abs() + r[(i, j)].abs();
            }
        }
        if update {
            let acabs = Mat::from_fn(n, n, |i, j| ac[(i, j)].abs());
            dsyr2k(uplo, tranat, epsn, acabs.as_ref(), xabs.as_ref(), 1.0, r.as_mut());
        } else {
            let tabs = Mat::from_fn(n, n, |i, j| if i <= j + 1 { t[(i, j)].abs() } else { 0.0 });
            let mut tmp = Mat::<f64>::zeros(n, n);
            mb01ud(Side::Left, tranat, epsn, tabs.as_ref(), xabs.as_ref(), tmp.as_mut())?;
            sb02qd_symsum(uplo, tmp.as_mut(), Mat::<f64>::zeros(n, n).as_ref());
            for j in 0..n {
                let rows = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
                for i in rows {
                    r[(i, j)] += tmp[(i, j)];
                }
            }
        }
        let gabs = Mat::from_fn(n, n, |i, j| g[(i, j)].abs());
        mb01ru(uplo, trana, 1.0, eps * (2 * (n + 1)) as f64, r.as_mut(), xabs.as_ref(), gabs.as_ref())?;

        let xanorm = dlansy(Norm::Max, uplo, x);
        let qx = sb03qx(trana, uplo, xanorm, t, uo, r.as_mut())?;
        res.ferr = Some(qx.ferr);
        res.perturbed = qx.perturbed;
    }
    Ok(res)
}

pub(crate) fn uplo_part(uplo: Uplo) -> crate::types::Part {
    match uplo {
        Uplo::Upper => crate::types::Part::Upper,
        Uplo::Lower => crate::types::Part::Lower,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn quick_returns() {
        let e = Mat::<f64>::zeros(0, 0);
        let mut t = Mat::<f64>::zeros(0, 0);
        let mut u = Mat::<f64>::zeros(0, 0);
        let r = sb02qd(
            Sb02qdJob::Both,
            Sb02qdFact::NotFactored,
            Trans::No,
            Uplo::Upper,
            Sb02qdLyapun::Original,
            e.as_ref(),
            t.as_mut(),
            u.as_mut(),
            e.as_ref(),
            e.as_ref(),
            e.as_ref(),
        )
        .unwrap();
        assert_eq!((r.rcond, r.ferr), (Some(1.0), Some(0.0)));
        let a = mat![[1.0]];
        let z = mat![[0.0]];
        let mut t = mat![[0.0]];
        let mut u = mat![[0.0]];
        let r = sb02qd(
            Sb02qdJob::Both,
            Sb02qdFact::NotFactored,
            Trans::No,
            Uplo::Upper,
            Sb02qdLyapun::Original,
            a.as_ref(),
            t.as_mut(),
            u.as_mut(),
            z.as_ref(),
            z.as_ref(),
            z.as_ref(),
        )
        .unwrap();
        assert_eq!((r.rcond, r.ferr), (Some(0.0), Some(0.0)));
    }
}
