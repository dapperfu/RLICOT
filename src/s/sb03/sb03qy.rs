//! SB03QY: separation and Theta-norm estimates for a continuous-time
//! Lyapunov operator (SSS-SB03QY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03qx::{sb03qx_congr, sb03qx_lyap, sb03qx_uplo};
use crate::error::{Error, Result};
use crate::la::dlacon::dlacon;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::level3::dsyr2k;
use crate::m::ma02::ma02ed;
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// What SB03QY / SB03SY estimate (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03qyJob {
    /// 'S': the separation only.
    Sep,
    /// 'T': the Theta norm only.
    Thnorm,
    /// 'B': both.
    Both,
}

/// Outputs of [`sb03qy`] and [`super::sb03sy`]. A value is `None` when it
/// was not requested, when `n == 0`, or (for `thnorm`) when `sep == 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb03qyResult {
    /// Estimated separation `sep(op(A), -op(A)')` (SEPD for SB03SY).
    pub sep: Option<f64>,
    /// Estimated 1-norm of the Theta operator.
    pub thnorm: Option<f64>,
    /// Fortran INFO = N+1: the Lyapunov solver used perturbed values.
    pub perturbed: bool,
}

/// Shared body of SB03QY (`discrete = false`) and SB03SY (`discrete = true`).
pub(crate) fn sb03qy_estimate(
    discrete: bool,
    job: Sb03qyJob,
    trana: Trans,
    t: MatRef<'_, f64>,
    u: Option<MatRef<'_, f64>>,
    x: MatRef<'_, f64>,
) -> Result<Sb03qyResult> {
    let n = t.nrows();
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if let Some(u) = u {
        if u.nrows() != n || u.ncols() != n {
            return Err(Error::IllegalArgument("U"));
        }
    }
    if job != Sb03qyJob::Sep && (x.nrows() != n || x.ncols() != n) {
        return Err(Error::IllegalArgument("X"));
    }
    let mut res = Sb03qyResult { sep: None, thnorm: None, perturbed: false };
    if n == 0 {
        return Ok(res);
    }
    let tranat = if trana == Trans::No { Trans::Yes } else { Trans::No };
    let bignum = 1.0 / dlamch(Mach::SafeMin);
    let mut scale = 1.0;
    let mut err: Option<Error> = None;
    // One application of the (Theta-)operator; `kase2` is Fortran KASE = 2.
    let run = |theta: bool, scale: &mut f64, perturbed: &mut bool, x_vec: &mut [f64], kase2: bool| -> Result<()> {
        let mut w = MatMut::from_column_major_slice_mut(x_vec, n, n);
        let uplo = sb03qx_uplo(w.as_ref());
        if theta {
            ma02ed(uplo, w.as_mut())?;
            let mut tmp = Mat::<f64>::zeros(n, n);
            dsyr2k(uplo, tranat, 1.0, w.as_ref(), x, 0.0, tmp.as_mut());
            for j in 0..n {
                let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..n };
                for i in rows {
                    w[(i, j)] = tmp[(i, j)];
                }
            }
        }
        if let Some(u) = u {
            sb03qx_congr(uplo, Trans::Yes, u, w.as_mut())?;
        }
        ma02ed(uplo, w.as_mut())?;
        let (s, p) = sb03qx_lyap(discrete, if kase2 { tranat } else { trana }, t, w.as_mut())?;
        *scale = s;
        *perturbed |= p;
        if let Some(u) = u {
            sb03qx_congr(uplo, Trans::No, u, w.as_mut())?;
            ma02ed(uplo, w.as_mut())?;
        }
        Ok(())
    };
    if job != Sb03qyJob::Thnorm {
        let est = dlacon(n * n, |v, k2| {
            if let Err(e) = run(false, &mut scale, &mut res.perturbed, v, k2) {
                err.get_or_insert(e);
            }
        });
        let sep = if est > scale || scale < est * bignum { scale / est } else { bignum };
        res.sep = Some(sep);
        if sep == 0.0 {
            return err.map_or(Ok(res), Err);
        }
    }
    if job != Sb03qyJob::Sep {
        let est = dlacon(n * n, |v, k2| {
            if let Err(e) = run(true, &mut scale, &mut res.perturbed, v, k2) {
                err.get_or_insert(e);
            }
        });
        res.thnorm = Some(if est < scale || est < scale * bignum { est / scale } else { bignum });
    }
    err.map_or(Ok(res), Err)
}

/// SB03QY: estimate the separation between `op(A)` and `-op(A)'` and/or
/// the 1-norm of the Theta operator for the continuous-time Lyapunov
/// equation `op(A)'*X + X*op(A) = C`, from the real Schur form
/// `T = U'*A*U`. `u = Some(U)` is LYAPUN = 'O', `None` is 'R'. `x` (the
/// solution, N-by-N) is only read when `job` is not [`Sb03qyJob::Sep`].
///
/// Purpose: condition estimation kernel of the Lyapunov estimator SB03TD.
/// Rationale: DLACON's reverse communication becomes DLACON callbacks; the
/// operator steps keep the Fortran order and transposes.
/// Assumptions: `t` is in Schur canonical form; `u` is orthogonal.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03qy(
    job: Sb03qyJob,
    trana: Trans,
    t: MatRef<'_, f64>,
    u: Option<MatRef<'_, f64>>,
    x: MatRef<'_, f64>,
) -> Result<Sb03qyResult> {
    sb03qy_estimate(false, job, trana, t, u, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn sep_of_diagonal() {
        // sep(A, -A') for A = diag(-1, -2) is min |a_i + a_j| = 2 (exact here).
        let t = mat![[-1.0, 0.0], [0.0, -2.0]];
        let x = Mat::<f64>::identity(2, 2);
        let r = sb03qy(Sb03qyJob::Both, Trans::No, t.as_ref(), None, x.as_ref()).unwrap();
        assert!((r.sep.unwrap() - 2.0).abs() < 1e-12);
        assert!(r.thnorm.unwrap() > 0.0);
    }
}
