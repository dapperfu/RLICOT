//! SB02SD: condition and forward error estimates for the discrete-time
//! algebraic Riccati equation (SSS-SB02SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb02qd::{
    sb02qd_check, sb02qd_congr, sb02qd_lanhs1, sb02qd_loup, sb02qd_ratio, sb02qd_rcond, sb02qd_sym, uplo_part,
    Sb02qdFact, Sb02qdJob, Sb02qdLyapun, Sb02qdResult,
};
use crate::error::{Error, Result};
use crate::la::aux::dlacpy;
use crate::la::dgees::dgees;
use crate::la::dgesv::dgesv;
use crate::la::dlacon::dlacon;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::level3::dgemm;
use crate::m::ma02::ma02ed;
use crate::m::mb01::{mb01ru, mb01rx, mb01ry, mb01ud};
use crate::s::sb03::{sb03mx, sb03sx, sb03sy, Sb03qyJob};
use crate::types::{Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// SB02SD: estimate the reciprocal condition number and/or a forward error
/// bound for the solution `X` of the discrete-time Riccati equation
/// `X = op(A)'*X*inv(I + G*X)*op(A) + Q`, with `Ac = inv(I + G*X)*A`
/// (`Trans::No`) or `A*inv(I + X*G)` (`Trans::Yes`). Arguments as
/// [`super::sb02qd`]; `sep` of the result is SEPD.
///
/// Errors: `Computation { info: i }`, `1 <= i <= N`, when DGEES fails.
///
/// Purpose: condition and accuracy estimation for discrete-time Riccati solvers.
/// Rationale: Same steps as the Fortran: Ac by DGESV (a singular `I + G*X`
/// leaves `A` unsolved, as LAPACK), DGEES, SB03SY for sepd and norm(Theta),
/// a DLACON callback for norm(Pi), the residual with rounding terms, and
/// SB03SX for the error bound.
/// Assumptions: `t` is in Schur canonical form and `u` orthogonal when supplied.
/// Constraints: no workspace arguments; INFO = N+1 is `perturbed`. For
/// LYAPUN = 'R' the last rounding term passes the full matrix
/// `|X|*op(|T|)` to MB01RY, which reads only its Hessenberg part; this
/// follows the Fortran.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb02sd(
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
    if update || nofact {
        let mut ig = Mat::<f64>::identity(n, n);
        dgemm(Trans::No, Trans::No, 1.0, gs.as_ref(), x, 1.0, ig.as_mut());
        if trana == Trans::No {
            ac.copy_from(a);
            let _ = dgesv(ig.as_mut(), ac.as_mut());
        } else {
            ac.copy_from(a.transpose());
            let _ = dgesv(ig.as_mut(), ac.as_mut());
            ac = ac.transpose().to_owned();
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

    // XMA = X*op(Ac) or X*op(T).
    let mut xma = Mat::<f64>::zeros(n, n);
    if update {
        dgemm(Trans::No, trana, 1.0, x, ac.as_ref(), 0.0, xma.as_mut());
    } else {
        mb01ud(Side::Right, trana, 1.0, t, x, xma.as_mut())?;
    }

    if !jobe {
        let sy = sb03sy(Sb03qyJob::Both, trana, t, uo, xma.as_ref())?;
        res.perturbed = sy.perturbed;
        let sepd = sy.sep.unwrap_or(0.0);
        res.sep = Some(sepd);
        if sepd == 0.0 {
            res.rcond = Some(0.0);
            if job == Sb02qdJob::Both {
                res.ferr = Some(1.0);
            }
            return Ok(res);
        }
        let thnorm = sy.thnorm.unwrap_or(0.0);
        let mut scale = 1.0;
        let mut err: Option<Error> = None;
        let xr = xma.as_ref();
        let est = dlacon(n * n, |v, kase2| {
            let mut w = MatMut::from_column_major_slice_mut(v, n, n);
            let step = (|| -> Result<()> {
                let loup = sb02qd_loup(w.as_ref());
                // RHS = op(Ac)'*X*W*X*op(Ac).
                sb02qd_congr(loup, tranat, xr, w.as_mut())?;
                if let Some(u) = uo {
                    sb02qd_congr(loup, Trans::Yes, u, w.as_mut())?;
                }
                ma02ed(loup, w.as_mut())?;
                scale = sb03mx(if kase2 { tranat } else { trana }, t, w.as_mut())?.scale;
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
        res.rcond = Some(sb02qd_rcond(sepd, xnorm, anorm, gnorm, qnorm, thnorm, pinorm));
    }

    if !jobc {
        let tri = |j: usize| if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
        // Triangle of R = Q - X + ...
        let mut r = Mat::<f64>::zeros(n, n);
        dlacpy(uplo_part(uplo), q, r.as_mut());
        for j in 0..n {
            for i in tri(j) {
                r[(i, j)] += -x[(i, j)];
            }
        }
        if update {
            mb01rx(Side::Left, uplo, tranat, 1.0, 1.0, r.as_mut(), a, xma.as_ref())?;
        } else {
            mb01ry(Side::Left, uplo, tranat, 1.0, 1.0, r.as_mut(), t, xma.as_ref())?;
            let mut xbs = Mat::<f64>::zeros(n, n);
            dgemm(Trans::No, Trans::No, 1.0, gs.as_ref(), xma.as_ref(), 0.0, xbs.as_mut());
            mb01rx(Side::Left, uplo, Trans::Yes, 1.0, 1.0, r.as_mut(), xma.as_ref(), xbs.as_ref())?;
        }

        let eps = dlamch(Mach::Eps);
        let epsn = eps * (n + 4) as f64;
        let epst = eps * (2 * (n + 1)) as f64;
        let temp = eps * 4.0;
        let xabs = Mat::from_fn(n, n, |i, j| x[(i, j)].abs());
        for j in 0..n {
            for i in tri(j) {
                r[(i, j)] = temp * (q[(i, j)].abs() + x[(i, j)].abs()) + r[(i, j)].abs();
            }
        }
        let gabs = Mat::from_fn(n, n, |i, j| g[(i, j)].abs());
        if update {
            let acabs = Mat::from_fn(n, n, |i, j| ac[(i, j)].abs());
            dgemm(Trans::No, trana, 1.0, xabs.as_ref(), acabs.as_ref(), 0.0, xma.as_mut());
            mb01rx(Side::Left, uplo, tranat, 1.0, epsn, r.as_mut(), acabs.as_ref(), xma.as_ref())?;
            mb01ru(uplo, tranat, 1.0, epst, r.as_mut(), xma.as_ref(), gabs.as_ref())?;
        } else {
            let tabs = Mat::from_fn(n, n, |i, j| if i <= j + 1 { t[(i, j)].abs() } else { 0.0 });
            mb01ud(Side::Right, trana, 1.0, tabs.as_ref(), xabs.as_ref(), xma.as_mut())?;
            mb01ry(Side::Left, uplo, tranat, 1.0, epsn, r.as_mut(), tabs.as_ref(), xma.as_ref())?;
            let gsabs = sb02qd_sym(uplo, gabs.as_ref())?;
            let mut xbs = Mat::<f64>::zeros(n, n);
            dgemm(Trans::No, Trans::No, 1.0, gsabs.as_ref(), xma.as_ref(), 0.0, xbs.as_mut());
            mb01ry(Side::Left, uplo, tranat, 1.0, epst, r.as_mut(), xma.as_ref(), xbs.as_ref())?;
        }

        let xanorm = dlansy(Norm::Max, uplo, x);
        let sx = sb03sx(trana, uplo, xanorm, t, uo, r.as_mut())?;
        res.ferr = Some(sx.ferr);
        res.perturbed = sx.perturbed;
    }
    Ok(res)
}
