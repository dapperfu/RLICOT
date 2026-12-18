//! DTRCON: reciprocal condition number of a triangular matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dlange::Norm;
use crate::la::dlantr::dlantr;
use crate::la::dtrsm::solve_col;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// Purpose: RCOND = 1 / (norm(A) * est(norm(inv(A)))) in the 1-norm (`Norm::One`) or infinity-norm (`Norm::Inf`).
/// Rationale: Follows LAPACK DTRCON with DLACN2; the scaled solves of DLATRS
/// are plain substitutions, the same result whenever no scaling is needed.
/// Assumptions: `a` is square; only its `uplo` triangle is read.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtrcon(norm: Norm, uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    if n == 0 {
        return 1.0;
    }
    let onenrm = norm != Norm::Inf;
    let anorm = dlantr(if onenrm { Norm::One } else { Norm::Inf }, uplo, diag, a);
    if anorm <= 0.0 {
        return 0.0;
    }
    let mut finite = true;
    let ainvnm = dlacn2(n, |t, x| {
        // KASE = KASE1 (first operator) solves with op = A for the 1-norm.
        let tr = if t == onenrm { Trans::Yes } else { Trans::No };
        let y = solve_col(uplo, tr, diag, a, x.to_vec());
        finite &= y.iter().all(|v| v.is_finite());
        x.copy_from_slice(&y);
    });
    if !finite || ainvnm == 0.0 {
        return 0.0;
    }
    (1.0 / anorm) / ainvnm
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_and_singular() {
        let a = mat![[2.0, 0.0], [0.0, 4.0]];
        assert!((dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, a.as_ref()) - 0.5).abs() < 1e-15);
        let s = mat![[1.0, 1.0], [0.0, 0.0]];
        assert_eq!(dtrcon(Norm::Inf, Uplo::Upper, Diag::NonUnit, s.as_ref()), 0.0);
    }
}
