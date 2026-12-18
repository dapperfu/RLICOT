//! DGECON: reciprocal condition number of a general matrix from its LU factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dlange::Norm;
use crate::la::dtrsm::solve_col;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// Purpose: DGECON: RCOND = 1 / (anorm * est(norm(inv(A)))) in the 1-norm
/// (`Norm::One`) or infinity-norm (`Norm::Inf`), with `af` the DGETRF factors
/// and `anorm` the matching norm of the original A.
/// Rationale: DLACN2 drives solves with L and U as in LAPACK; the DLATRS
/// scaled solves are plain substitutions (identical when no scaling occurs).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgecon(norm: Norm, af: MatRef<'_, f64>, anorm: f64) -> f64 {
    let n = af.nrows();
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 {
        return 0.0;
    }
    let onenrm = norm != Norm::Inf;
    let mut finite = true;
    let ainvnm = dlacn2(n, |t, x| {
        let y = if t != onenrm {
            let y = solve_col(Uplo::Lower, Trans::No, Diag::Unit, af, x.to_vec());
            solve_col(Uplo::Upper, Trans::No, Diag::NonUnit, af, y)
        } else {
            let y = solve_col(Uplo::Upper, Trans::Yes, Diag::NonUnit, af, x.to_vec());
            solve_col(Uplo::Lower, Trans::Yes, Diag::Unit, af, y)
        };
        finite &= y.iter().all(|v| v.is_finite());
        x.copy_from_slice(&y);
    });
    if !finite || ainvnm == 0.0 {
        return 0.0;
    }
    (1.0 / ainvnm) / anorm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use crate::la::dlange::dlange;
    use faer::mat;

    #[test]
    fn small_matrix_exact() {
        let a = mat![[4.0, 1.0], [2.0, 3.0]];
        let mut af = a.clone();
        dgetrf(af.as_mut());
        // inv(A) = [[0.3, -0.1], [-0.2, 0.4]]: 1-norm 0.5, A 1-norm 6.
        let rc = dgecon(Norm::One, af.as_ref(), dlange(Norm::One, a.as_ref()));
        assert!((rc - 1.0 / 3.0).abs() < 1e-14);
    }
}
