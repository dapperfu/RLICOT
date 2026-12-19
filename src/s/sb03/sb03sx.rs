//! SB03SX: forward error bound for the solution of a discrete-time
//! Lyapunov equation `op(A)'*X*op(A) - X = C` (SSS-SB03SX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03qx::{sb03qx_estimate, Sb03qxResult};
use crate::error::Result;
use crate::types::{Trans, Uplo};
use faer::{MatMut, MatRef};

/// SB03SX: estimate the forward error bound of the solution `X` of the
/// discrete-time Lyapunov equation `op(A)'*X*op(A) - X = C`, given the real
/// Schur form `T = U'*A*U`. Arguments and result as in [`super::sb03qx`]:
/// `u = Some(U)` is LYAPUN = 'O', `None` is 'R'; `r` (the `uplo` triangle
/// of the absolute residual with error bounds) is made fully symmetric.
///
/// Purpose: forward error estimation for the discrete Lyapunov condition estimator SB03UD.
/// Rationale: The Fortran differs from SB03QX only in calling SB03MX
/// instead of SB03MY, so both share one estimator body.
/// Assumptions: `t` is in Schur canonical form; `u` is orthogonal.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03sx(
    trana: Trans,
    uplo: Uplo,
    xanorm: f64,
    t: MatRef<'_, f64>,
    u: Option<MatRef<'_, f64>>,
    r: MatMut<'_, f64>,
) -> Result<Sb03qxResult> {
    sb03qx_estimate(true, trana, uplo, xanorm, t, u, r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn bound_in_range() {
        let t = mat![[0.5, 0.2], [0.0, -0.3]];
        let mut r = Mat::<f64>::identity(2, 2);
        let res = sb03sx(Trans::Yes, Uplo::Lower, 2.0, t.as_ref(), None, r.as_mut()).unwrap();
        assert!(res.ferr > 0.0 && res.ferr <= 1.0 && !res.perturbed);
    }
}
