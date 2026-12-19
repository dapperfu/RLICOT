//! SB03QD: conditioning and forward error bound for the continuous-time
//! Lyapunov equation `op(A)'*X + X*op(A) = scale*C` (SSS-SB03QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03qx::sb03qx;
use super::sb03qy::{sb03qy, Sb03qyJob};
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{norm_of, Norm};
use crate::la::dlansy::dlansy;
use crate::la::level3::dsyr2k;
use crate::m::mb01::{mb01ud, mb01uw};
use crate::types::{Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// What SB03QD / SB03SD compute (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03qdJob {
    /// 'C': the reciprocal condition number only.
    Rcond,
    /// 'E': the forward error bound only.
    Ferr,
    /// 'B': both.
    Both,
}

/// Whether the Schur factorization is supplied (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03qdFact {
    /// 'F': `t` (and `u` for `Original`) hold the Schur factors of `A`.
    Factored,
    /// 'N': compute `t` (and `u` for `Original`) from `a`.
    NotFactored,
}

/// Which equation `X` solves (Fortran LYAPUN).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03qdLyapun {
    /// 'O': the original equation in `A`; `u` is used.
    Original,
    /// 'R': the reduced equation in `T`; `u` is not referenced.
    Reduced,
}

/// Outputs of [`sb03qd`] and [`super::sb03sd`]. A value is `None` when not requested.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb03qd {
    /// Estimated separation (SEP, or SEPD for SB03SD); JOB = 'C' or 'B', N > 0.
    pub sep: Option<f64>,
    /// Estimated reciprocal condition number; JOB = 'C' or 'B'.
    pub rcond: Option<f64>,
    /// Estimated relative forward error bound; JOB = 'E' or 'B'.
    pub ferr: Option<f64>,
    /// Fortran INFO = N+1: the Lyapunov solver of the last estimator used perturbed values.
    pub perturbed: bool,
}

/// Shared argument checks and Schur step of SB03QD / SB03SD. Returns `(update, nofact)`.
pub(crate) fn sb03qd_check(
    fact: Sb03qdFact,
    lyapun: Sb03qdLyapun,
    scale: f64,
    a: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
) -> Result<(bool, bool)> {
    let n = t.nrows();
    let update = lyapun == Sb03qdLyapun::Original;
    let nofact = fact == Sb03qdFact::NotFactored;
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if !(0.0..=1.0).contains(&scale) {
        return Err(Error::IllegalArgument("SCALE"));
    }
    if (update || nofact) && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if update && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    if c.nrows() != n || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if x.nrows() != n || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    Ok((update, nofact))
}

/// `T := A` and its real Schur form, with vectors in `u` when `update`.
pub(crate) fn sb03qd_schur(update: bool, a: MatRef<'_, f64>, mut t: MatMut<'_, f64>, u: MatMut<'_, f64>) -> Result<()> {
    let n = t.nrows();
    t.copy_from(a);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    if update {
        dgees(t, u, &mut wr, &mut wi)
    } else {
        let mut vs = Mat::<f64>::zeros(n, n);
        dgees(t, vs.as_mut(), &mut wr, &mut wi)
    }
}

/// Whether `A` (or the Hessenberg part of `T`) is the identity.
pub(crate) fn sb03qd_is_identity(m: MatRef<'_, f64>, hess: bool) -> bool {
    let n = m.nrows();
    (0..n).all(|j| (0..n).all(|i| (hess && i > j + 1) || m[(i, j)] == if i == j { 1.0 } else { 0.0 }))
}

/// `R(i,j) += R(j,i)` over the `uplo` triangle (the DAXPY row-to-column loops).
pub(crate) fn add_transpose(uplo: Uplo, mut r: MatMut<'_, f64>) {
    let n = r.nrows();
    for j in 0..n {
        let rng = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
        for i in rng {
            r[(i, j)] += r[(j, i)];
        }
    }
}

/// Indices of the `uplo` triangle, column by column.
pub(crate) fn tri(uplo: Uplo, n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |j| {
        let rng = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
        rng.map(move |i| (i, j))
    })
}

/// SB03QD: estimate the conditioning and/or a forward error bound for the
/// solution `X` of `op(A)'*X + X*op(A) = scale*C` (`A`, `C`, `X` N-by-N, `C`
/// and `X` symmetric, `uplo` triangle used). With `NotFactored`, `t` receives
/// the real Schur form of `a` (and `u` its vectors for `Original`); with
/// `Factored`, `t` (and `u` for `Original`) must hold it. `a` is not referenced
/// (any shape) for `Factored` with `Reduced`; `u` is not referenced (any shape) for `Reduced`.
///
/// Purpose: condition and error estimator paired with the SB03MD solver.
/// Rationale: Same steps as the Fortran: norms, the `A = I`/`A = 0` shortcuts,
/// DGEES, SB03QY, residual with DSYR2K or MB01UD, the absolute error bound,
/// and SB03QX. `perturbed` is the INFO left by the last estimator called
/// (SB03QY for JOB = 'C', SB03QX otherwise), as in the Fortran.
/// Assumptions: for `Factored`, `t` is in Schur canonical form.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb03qd(
    job: Sb03qdJob,
    fact: Sb03qdFact,
    trana: Trans,
    uplo: Uplo,
    lyapun: Sb03qdLyapun,
    scale: f64,
    a: MatRef<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    c: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
) -> Result<Sb03qd> {
    let (update, nofact) = sb03qd_check(fact, lyapun, scale, a, t.as_ref(), u.as_ref(), c, x)?;
    let n = t.nrows();
    let jobc = job == Sb03qdJob::Rcond;
    let jobe = job == Sb03qdJob::Ferr;
    let mut res = Sb03qd { sep: None, rcond: None, ferr: None, perturbed: false };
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
    let anorm = if nofact || update {
        norm_of(Norm::One, a, |_, _| true, false)
    } else {
        norm_of(Norm::One, t.as_ref(), |i, j| i <= j + 1, false)
    };
    if anorm == 1.0 {
        let ident = if nofact || update { sb03qd_is_identity(a, false) } else { sb03qd_is_identity(t.as_ref(), true) };
        if ident {
            if !jobe {
                res.sep = Some(2.0);
                res.rcond = Some(1.0);
            }
            if !jobc {
                let mut w = x.to_owned();
                for (i, j) in tri(uplo, n) {
                    w[(i, j)] -= scale / 2.0 * c[(i, j)];
                }
                res.ferr = Some((dlansy(Norm::One, uplo, w.as_ref()) / xnorm).min(1.0));
            }
            return Ok(res);
        }
    } else if anorm == 0.0 {
        if !jobe {
            res.sep = Some(0.0);
            res.rcond = Some(0.0);
        }
        if !jobc {
            res.ferr = Some(1.0);
        }
        return Ok(res);
    }
    let cnorm = dlansy(Norm::One, uplo, c);
    if nofact {
        sb03qd_schur(update, a, t.as_mut(), u.as_mut())?;
    }
    let t = t.as_ref();
    let uo = if update { Some(u.as_ref()) } else { None };
    if !jobe {
        let q = sb03qy(Sb03qyJob::Both, trana, t, uo, x)?;
        res.perturbed = q.perturbed;
        let sep = q.sep.unwrap_or(0.0);
        res.sep = Some(sep);
        if sep == 0.0 {
            res.rcond = Some(0.0);
            if !jobc {
                res.ferr = Some(1.0);
            }
            return Ok(res);
        }
        let thnorm = q.thnorm.unwrap_or(0.0);
        let tmax = sep.max(xnorm).max(anorm);
        let (temp, denom) = if tmax <= 1.0 {
            (sep * xnorm, scale * cnorm + (sep * anorm) * thnorm)
        } else {
            ((sep / tmax) * (xnorm / tmax), (scale / tmax) * (cnorm / tmax) + ((sep / tmax) * (anorm / tmax)) * thnorm)
        };
        res.rcond = Some(if temp >= denom { 1.0 } else { temp / denom });
    }
    if !jobc {
        let tranat = if trana == Trans::No { Trans::Yes } else { Trans::No };
        let mut r = Mat::<f64>::zeros(n, n);
        if update {
            for (i, j) in tri(uplo, n) {
                r[(i, j)] = c[(i, j)];
            }
            dsyr2k(uplo, tranat, 1.0, a, x, -scale, r.as_mut());
        } else {
            mb01ud(Side::Right, trana, 1.0, t, x, r.as_mut())?;
            add_transpose(uplo, r.as_mut());
            for (i, j) in tri(uplo, n) {
                r[(i, j)] -= scale * c[(i, j)];
            }
        }
        let eps = dlamch(Mach::Eps);
        let epsn = eps * (n + 3) as f64;
        let temp = eps * 3.0 * scale;
        let mut xbs = Mat::<f64>::from_fn(n, n, |i, j| x[(i, j)].abs());
        for (i, j) in tri(uplo, n) {
            r[(i, j)] = temp * c[(i, j)].abs() + r[(i, j)].abs();
        }
        if update {
            let abs = Mat::<f64>::from_fn(n, n, |i, j| a[(i, j)].abs());
            dsyr2k(uplo, tranat, epsn, abs.as_ref(), xbs.as_ref(), 1.0, r.as_mut());
        } else {
            let abs = Mat::<f64>::from_fn(n, n, |i, j| if i <= j + 1 { t[(i, j)].abs() } else { 0.0 });
            mb01uw(Side::Left, tranat, epsn, abs.as_ref(), xbs.as_mut())?;
            add_transpose(uplo, xbs.as_mut());
            for (i, j) in tri(uplo, n) {
                r[(i, j)] += xbs[(i, j)];
            }
        }
        let xanorm = dlansy(Norm::Max, uplo, x);
        let q = sb03qx(trana, uplo, xanorm, t, uo, r.as_mut())?;
        res.ferr = Some(q.ferr);
        res.perturbed = q.perturbed;
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn identity_shortcut() {
        let a = Mat::<f64>::identity(2, 2);
        let x = mat![[1.0, 0.0], [0.0, 1.0]];
        let c = mat![[2.0, 0.0], [0.0, 2.0]];
        let (mut t, mut u) = (Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 2));
        let r = sb03qd(Sb03qdJob::Both, Sb03qdFact::NotFactored, Trans::No, Uplo::Upper, Sb03qdLyapun::Original, 1.0,
            a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_ref()).unwrap();
        assert_eq!(r.sep, Some(2.0));
        assert_eq!(r.rcond, Some(1.0));
        assert_eq!(r.ferr, Some(0.0));
    }
}
