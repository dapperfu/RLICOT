//! DSYCON: reciprocal 1-norm condition number of a symmetric matrix factored by DSYTRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dsytrs::dsytrs;
use crate::types::Uplo;
use faer::{Mat, MatRef};

/// DSYCON: `1 / (anorm ||A^-1||_1)` with A factored in `f`/`ipiv` by
/// [`crate::la::dsytrf::dsytrf`] and `anorm = ||A||_1`. Returns 0 if D has a
/// zero 1x1 block, 1 for n = 0.
/// Purpose: SB02ND checks the indefinite R for numerical singularity.
/// Rationale: as in dpocon here, ||A^-1||_1 is computed exactly rather than estimated; the exact value is never below LAPACK's estimate.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsycon(uplo: Uplo, f: MatRef<'_, f64>, ipiv: &[isize], anorm: f64) -> f64 {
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
    let mut inv = Mat::<f64>::identity(n, n);
    dsytrs(uplo, f, ipiv, inv.as_mut());
    let nrm = (0..n).map(|j| (0..n).map(|i| inv[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
    let r = 1.0 / (anorm * nrm);
    if r.is_finite() { r } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dsytrf::dsytrf;
    use faer::mat;

    #[test]
    fn diagonal_indefinite() {
        let mut f = mat![[2.0, 0.0], [0.0, -4.0]];
        let (ipiv, _) = dsytrf(Uplo::Upper, f.as_mut());
        // ||A||_1 = 4, ||A^-1||_1 = 1/2.
        assert!((dsycon(Uplo::Upper, f.as_ref(), &ipiv, 4.0) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn swap_pair() {
        let mut f = mat![[0.0, 1.0], [1.0, 0.0]];
        let (ipiv, info) = dsytrf(Uplo::Lower, f.as_mut());
        assert_eq!(info, None);
        assert!((dsycon(Uplo::Lower, f.as_ref(), &ipiv, 1.0) - 1.0).abs() < 1e-15);
    }
}
