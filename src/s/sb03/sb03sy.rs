//! SB03SY: separation and Theta-norm estimates for a discrete-time
//! Lyapunov operator (SSS-SB03SY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03qy::{sb03qy_estimate, Sb03qyJob, Sb03qyResult};
use crate::error::Result;
use crate::types::Trans;
use faer::MatRef;

/// SB03SY: estimate the separation `sepd(op(A), op(A)')` (returned in
/// `sep`) and/or the 1-norm of the Theta operator for the discrete-time
/// Lyapunov equation `op(A)'*X*op(A) - X = C`, from the real Schur form
/// `T = U'*A*U`. Arguments and result as in [`super::sb03qy`]; `xa` is
/// `X*op(A)` and is only read when `job` is not [`Sb03qyJob::Sep`].
///
/// Purpose: condition estimation kernel of the discrete Lyapunov estimator SB03UD.
/// Rationale: The Fortran differs from SB03QY only in calling SB03MX
/// instead of SB03MY, so both share one estimator body.
/// Assumptions: `t` is in Schur canonical form; `u` is orthogonal.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03sy(
    job: Sb03qyJob,
    trana: Trans,
    t: MatRef<'_, f64>,
    u: Option<MatRef<'_, f64>>,
    xa: MatRef<'_, f64>,
) -> Result<Sb03qyResult> {
    sb03qy_estimate(true, job, trana, t, u, xa)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn sepd_of_diagonal() {
        // sepd for A = diag(0.5, 0.25) is min |1 - a_i a_j| = 0.75.
        let t = mat![[0.5, 0.0], [0.0, 0.25]];
        let x = Mat::<f64>::identity(2, 2);
        let r = sb03sy(Sb03qyJob::Both, Trans::No, t.as_ref(), None, x.as_ref()).unwrap();
        assert!((r.sep.unwrap() - 0.75).abs() < 1e-12);
    }
}
