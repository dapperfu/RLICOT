//! SB03SD: conditioning and forward error bound for the discrete-time
//! Lyapunov equation `op(A)'*X*op(A) - X = scale*C` (SSS-SB03SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03qd::{sb03qd_check, sb03qd_is_identity, sb03qd_schur, tri, Sb03qd, Sb03qdFact, Sb03qdJob, Sb03qdLyapun};
use super::sb03qy::Sb03qyJob;
use super::sb03sx::sb03sx;
use super::sb03sy::sb03sy;
use crate::error::Result;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{norm_of, Norm};
use crate::la::dlansy::dlansy;
use crate::la::level3::dgemm;
use crate::m::ma02::ma02ed;
use crate::m::mb01::{mb01ru, mb01rx, mb01ry, mb01ud};
use crate::types::{Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// SB03SD: estimate the conditioning and/or a forward error bound for the
/// solution `X` of `op(A)'*X*op(A) - X = scale*C` (`A`, `C`, `X` N-by-N, `C`
/// and `X` symmetric, `uplo` triangle used). Arguments as for
/// [`super::sb03qd`]. `x` is used as workspace when a forward error bound is
/// requested: on exit its diagonal is restored and its `uplo` triangle is
/// copied from the other triangle, so a fully stored symmetric `X` is unchanged.
///
/// Purpose: condition and error estimator paired with the SB03MD discrete solver.
/// Rationale: Same steps as the Fortran: norms, the `A = I`/`A = 0` shortcuts,
/// DGEES, `X*op(A)`, SB03SY, residual with MB01RX/MB01RY, the absolute error
/// bound with MB01RU or MB01UD/MB01RY, and SB03SX. `perturbed` is the INFO
/// left by the last estimator called, as in the Fortran.
/// Assumptions: for `Factored`, `t` is in Schur canonical form.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb03sd(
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
    mut x: MatMut<'_, f64>,
) -> Result<Sb03qd> {
    let (update, nofact) = sb03qd_check(fact, lyapun, scale, a, t.as_ref(), u.as_ref(), c, x.as_ref())?;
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
    let xnorm = dlansy(Norm::One, uplo, x.as_ref());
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
                res.sep = Some(0.0);
                res.rcond = Some(0.0);
            }
            if !jobc {
                res.ferr = Some(1.0);
            }
            return Ok(res);
        }
    } else if anorm == 0.0 {
        if !jobe {
            res.sep = Some(1.0);
            res.rcond = Some(1.0);
        }
        if !jobc {
            let mut w = x.to_owned();
            for (i, j) in tri(uplo, n) {
                w[(i, j)] += scale * c[(i, j)];
            }
            res.ferr = Some((dlansy(Norm::One, uplo, w.as_ref()) / xnorm).min(1.0));
        }
        return Ok(res);
    }
    let cnorm = dlansy(Norm::One, uplo, c);
    if nofact {
        sb03qd_schur(update, a, t.as_mut(), u.as_mut())?;
    }
    let t = t.as_ref();
    let uo = if update { Some(u.as_ref()) } else { None };
    let mut xma = Mat::<f64>::zeros(n, n);
    if update {
        dgemm(Trans::No, trana, 1.0, x.as_ref(), a, 0.0, xma.as_mut());
    } else {
        mb01ud(Side::Right, trana, 1.0, t, x.as_ref(), xma.as_mut())?;
    }
    if !jobe {
        let q = sb03sy(Sb03qyJob::Both, trana, t, uo, xma.as_ref())?;
        res.perturbed = q.perturbed;
        let sepd = q.sep.unwrap_or(0.0);
        res.sep = Some(sepd);
        if sepd == 0.0 {
            res.rcond = Some(0.0);
            if !jobc {
                res.ferr = Some(1.0);
            }
            return Ok(res);
        }
        let thnorm = q.thnorm.unwrap_or(0.0);
        let tmax = sepd.max(xnorm).max(anorm);
        let (temp, denom) = if tmax <= 1.0 {
            (sepd * xnorm, scale * cnorm + (sepd * anorm) * thnorm)
        } else {
            ((sepd / tmax) * (xnorm / tmax), (scale / tmax) * (cnorm / tmax) + ((sepd / tmax) * (anorm / tmax)) * thnorm)
        };
        res.rcond = Some(if temp >= denom { 1.0 } else { temp / denom });
    }
    if !jobc {
        let tranat = if trana == Trans::No { Trans::Yes } else { Trans::No };
        let mut r = Mat::<f64>::zeros(n, n);
        for (i, j) in tri(uplo, n) {
            r[(i, j)] = c[(i, j)];
        }
        if update {
            mb01rx(Side::Left, uplo, tranat, scale, -1.0, r.as_mut(), a, xma.as_ref())?;
        } else {
            mb01ry(Side::Left, uplo, tranat, scale, -1.0, r.as_mut(), t, xma.as_ref())?;
        }
        for (i, j) in tri(uplo, n) {
            r[(i, j)] += x[(i, j)];
        }
        let eps = dlamch(Mach::Eps);
        let epsn = eps * (2 * n + 2) as f64;
        let abs = if update {
            Mat::<f64>::from_fn(n, n, |i, j| a[(i, j)].abs())
        } else {
            Mat::<f64>::from_fn(n, n, |i, j| if i <= j + 1 { t[(i, j)].abs() } else { 0.0 })
        };
        let diag: Vec<f64> = (0..n).map(|i| x[(i, i)]).collect();
        for (i, j) in tri(uplo, n) {
            let temp = x[(i, j)].abs();
            x[(i, j)] = temp;
            r[(i, j)] = r[(i, j)].abs() + eps * 3.0 * (scale * c[(i, j)].abs() + temp);
        }
        if update {
            mb01ru(uplo, tranat, 1.0, epsn, r.as_mut(), abs.as_ref(), x.as_ref())?;
        } else {
            let mut w = Mat::<f64>::zeros(n, n);
            mb01ud(Side::Right, trana, 1.0, abs.as_ref(), x.as_ref(), w.as_mut())?;
            mb01ry(Side::Left, uplo, tranat, 1.0, epsn, r.as_mut(), abs.as_ref(), w.as_ref())?;
        }
        for (i, d) in diag.into_iter().enumerate() {
            x[(i, i)] = d;
        }
        ma02ed(if uplo == Uplo::Lower { Uplo::Upper } else { Uplo::Lower }, x.as_mut())?;
        let xanorm = dlansy(Norm::Max, uplo, x.as_ref());
        let q = sb03sx(trana, uplo, xanorm, t, uo, r.as_mut())?;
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
        let mut x = mat![[1.0, 0.0], [0.0, 1.0]];
        let c = mat![[2.0, 0.0], [0.0, 2.0]];
        let (mut t, mut u) = (Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 2));
        let r = sb03sd(Sb03qdJob::Both, Sb03qdFact::NotFactored, Trans::No, Uplo::Upper, Sb03qdLyapun::Original, 1.0,
            a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_mut()).unwrap();
        assert_eq!((r.sep, r.rcond, r.ferr), (Some(0.0), Some(0.0), Some(1.0)));
    }
}
