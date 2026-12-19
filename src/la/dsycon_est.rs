//! DSYCON with the LAPACK DLACN2 estimate of `||A^-1||_1` (not the exact norm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dsytrs::dsytrs;
use crate::types::Uplo;
use faer::{Mat, MatRef};

/// Purpose: DSYCON as reference LAPACK computes it, for SLICOT routines that
/// return the estimate as an output (SB10KD RCOND(4), SB10ZD RCOND(4)).
/// Rationale: [`crate::la::dsycon::dsycon`] returns the exact reciprocal
/// condition number, which can differ from LAPACK's estimate by a large factor;
/// this keeps that function unchanged for its callers and follows DSYCON's
/// DLACN2 loop with DSYTRS solves.
/// Assumptions: `f`/`ipiv` come from [`crate::la::dsytrf::dsytrf`]; `anorm = ||A||_1`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsycon_est(uplo: Uplo, f: MatRef<'_, f64>, ipiv: &[isize], anorm: f64) -> f64 {
    let n = f.nrows();
    if n == 0 {
        return 1.0;
    }
    if anorm <= 0.0 {
        return 0.0;
    }
    if (0..n).any(|i| ipiv[i] > 0 && f[(i, i)] == 0.0) {
        return 0.0;
    }
    let ainvnm = dlacn2(n, |x, _| {
        let mut b = Mat::from_fn(n, 1, |i, _| x[i]);
        dsytrs(uplo, f, ipiv, b.as_mut());
        for i in 0..n {
            x[i] = b[(i, 0)];
        }
    });
    if ainvnm != 0.0 { (1.0 / ainvnm) / anorm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dsytrf::dsytrf;
    use faer::mat;

    #[test]
    fn diagonal_indefinite() {
        let mut f = mat![[2.0, 0.0], [0.0, -4.0]];
        let (ipiv, info) = dsytrf(Uplo::Upper, f.as_mut());
        assert!(info.is_none());
        // ||A||_1 = 4, ||A^-1||_1 = 1/2 (exact for a diagonal matrix).
        assert!((dsycon_est(Uplo::Upper, f.as_ref(), &ipiv, 4.0) - 0.5).abs() < 1e-15);
    }
}
