//! SB03QX: forward error bound for the solution of a continuous-time
//! Lyapunov equation `op(A)'*X + X*op(A) = C` (SSS-SB03QX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03mx::sb03mx;
use super::sb03my::sb03my;
use crate::error::{Error, Result};
use crate::la::dlacn2::dlacn2;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::m::ma02::ma02ed;
use crate::m::mb01::mb01ru;
use crate::types::{Trans, Uplo};
use faer::{MatMut, MatRef};

/// Outputs of [`sb03qx`] and [`super::sb03sx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb03qxResult {
    /// Estimated relative forward error bound `||X - Xtrue||_1 / ||X||_1`.
    pub ferr: f64,
    /// Fortran INFO = N+1: the Lyapunov solver used perturbed values
    /// (close or common eigenvalues); `ferr` is still computed.
    pub perturbed: bool,
}

/// Solve the reduced Lyapunov equation with SB03MX (`discrete`) or SB03MY.
pub(crate) fn sb03qx_lyap(discrete: bool, trans: Trans, t: MatRef<'_, f64>, c: MatMut<'_, f64>) -> Result<(f64, bool)> {
    if discrete {
        let r = sb03mx(trans, t, c)?;
        Ok((r.scale, r.perturbed))
    } else {
        sb03my(trans, t, c)
    }
}

/// Uplo with the larger 1-norm of the symmetric matrix `w` (ties: Upper).
pub(crate) fn sb03qx_uplo(w: MatRef<'_, f64>) -> Uplo {
    if dlansy(Norm::One, Uplo::Upper, w) >= dlansy(Norm::One, Uplo::Lower, w) {
        Uplo::Upper
    } else {
        Uplo::Lower
    }
}

/// `w := U' * W * U` (`trans = Yes`) or `U * W * U'` on the `uplo` triangle.
pub(crate) fn sb03qx_congr(uplo: Uplo, trans: Trans, u: MatRef<'_, f64>, mut w: MatMut<'_, f64>) -> Result<()> {
    let x = w.to_owned();
    mb01ru(uplo, trans, 0.0, 1.0, w.as_mut(), u, x.as_ref())
}

fn tri_mul(uplo: Uplo, r: MatRef<'_, f64>, mut w: MatMut<'_, f64>) {
    let n = w.nrows();
    for j in 0..n {
        let rows = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
        for i in rows {
            w[(i, j)] *= r[(i, j)];
        }
    }
}

/// Shared body of SB03QX (`discrete = false`) and SB03SX (`discrete = true`).
pub(crate) fn sb03qx_estimate(
    discrete: bool,
    trana: Trans,
    uplo: Uplo,
    xanorm: f64,
    t: MatRef<'_, f64>,
    u: Option<MatRef<'_, f64>>,
    mut r: MatMut<'_, f64>,
) -> Result<Sb03qxResult> {
    let n = t.nrows();
    if xanorm < 0.0 {
        return Err(Error::IllegalArgument("XANORM"));
    }
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if let Some(u) = u {
        if u.nrows() != n || u.ncols() != n {
            return Err(Error::IllegalArgument("U"));
        }
    }
    if r.nrows() != n || r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    let mut res = Sb03qxResult { ferr: 0.0, perturbed: false };
    if n == 0 || xanorm == 0.0 {
        return Ok(res);
    }
    let tranat = if trana == Trans::No { Trans::Yes } else { Trans::No };
    ma02ed(uplo, r.as_mut())?;
    let r = r.as_ref();
    let mut scale = 1.0;
    let mut err: Option<Error> = None;
    // dlacn2 `transpose = true` is the Fortran KASE = 2.
    let est = dlacn2(n * n, |x, kase2| {
        let mut w = MatMut::from_column_major_slice_mut(x, n, n);
        let uplow = sb03qx_uplo(w.as_ref());
        if kase2 {
            tri_mul(uplow, r, w.as_mut());
        }
        let step = (|| -> Result<()> {
            if let Some(u) = u {
                sb03qx_congr(uplow, Trans::Yes, u, w.as_mut())?;
            }
            ma02ed(uplow, w.as_mut())?;
            let (s, p) = sb03qx_lyap(discrete, if kase2 { trana } else { tranat }, t, w.as_mut())?;
            scale = s;
            res.perturbed |= p;
            if let Some(u) = u {
                sb03qx_congr(uplow, Trans::No, u, w.as_mut())?;
            }
            Ok(())
        })();
        if let Err(e) = step {
            err.get_or_insert(e);
        }
        if !kase2 {
            tri_mul(uplow, r, w.as_mut());
        }
        let _ = ma02ed(uplow, w.as_mut());
    });
    if let Some(e) = err {
        return Err(e);
    }
    let temp = xanorm * scale;
    res.ferr = if temp > est { est / temp } else { 1.0 };
    Ok(res)
}

/// SB03QX: estimate the forward error bound of the solution `X` of the
/// continuous-time Lyapunov equation `op(A)'*X + X*op(A) = C`, given the
/// real Schur form `T = U'*A*U` (`T` upper quasi-triangular, N-by-N).
/// `u = Some(U)` is Fortran LYAPUN = 'O' (original equation, solved via
/// `U`); `None` is LYAPUN = 'R' (reduced equation in `T`). `xanorm` is the
/// absolute norm of `X` (>= 0). `r` holds the `uplo` triangle of the
/// absolute residual matrix `R` with error bounds added; on exit it is the
/// full symmetric `R`.
///
/// Purpose: forward error estimation for the Lyapunov condition estimator SB03TD.
/// Rationale: The DLACON reverse-communication loop becomes a DLACN2
/// callback; the operator steps (R scaling, U congruence, SB03MY solves)
/// keep the Fortran order. MB01RU's in-place call is replaced by a
/// separate copy of the operand, which gives the same triangle.
/// Assumptions: `t` is in Schur canonical form; `u` is orthogonal.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03qx(
    trana: Trans,
    uplo: Uplo,
    xanorm: f64,
    t: MatRef<'_, f64>,
    u: Option<MatRef<'_, f64>>,
    r: MatMut<'_, f64>,
) -> Result<Sb03qxResult> {
    sb03qx_estimate(false, trana, uplo, xanorm, t, u, r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn zero_norm_and_args() {
        let t = mat![[-1.0, 2.0], [0.0, -3.0]];
        let mut r = Mat::<f64>::identity(2, 2);
        assert_eq!(sb03qx(Trans::No, Uplo::Upper, 0.0, t.as_ref(), None, r.as_mut()).unwrap().ferr, 0.0);
        assert!(sb03qx(Trans::No, Uplo::Upper, -1.0, t.as_ref(), None, r.as_mut()).is_err());
        let r1 = sb03qx(Trans::No, Uplo::Upper, 1.0, t.as_ref(), None, r.as_mut()).unwrap();
        assert!(r1.ferr > 0.0 && r1.ferr <= 1.0 && !r1.perturbed);
    }
}
