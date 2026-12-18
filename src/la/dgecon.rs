//! DGECON: reciprocal condition number estimate of a general matrix in the
//! 1-norm from its DGETRF factors. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// DGECON with NORM = '1': `1 / (anorm * est(||A^-1||_1))`, where `lu` holds
/// DGETRF's factors of A and `anorm` is `||A||_1` of the original matrix.
/// Returns 1 for `n = 0` and 0 when `anorm` is 0 or the inverse overflows.
/// Rationale: as in DTRCON here, DTRSV replaces DLATRS; overflow gives 0.
pub fn dgecon(lu: MatRef<'_, f64>, anorm: f64) -> f64 {
    let n = lu.nrows();
    assert_eq!(lu.ncols(), n);
    if n == 0 {
        return 1.0;
    }
    if !(anorm > 0.0) || (0..n).any(|i| lu[(i, i)] == 0.0) {
        return 0.0;
    }
    // inv(A) = inv(U) * inv(L) * P, and the 1-norm ignores the permutation.
    let ainvnm = dlacn2(n, |x, tr| {
        if tr {
            dtrsv(Uplo::Upper, Trans::Yes, Diag::NonUnit, lu, x.as_mut());
            dtrsv(Uplo::Lower, Trans::Yes, Diag::Unit, lu, x.as_mut());
        } else {
            dtrsv(Uplo::Lower, Trans::No, Diag::Unit, lu, x.as_mut());
            dtrsv(Uplo::Upper, Trans::No, Diag::NonUnit, lu, x.as_mut());
        }
    });
    if ainvnm.is_finite() && ainvnm != 0.0 { (1.0 / ainvnm) / anorm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn estimates() {
        // A = [4 3; 6 3], inv = [-0.5 0.5; 1 -2/3]: norms 7 and 5/3.
        let a = mat![[4.0, 3.0], [6.0, 3.0]];
        let mut lu = a.clone();
        dgetrf(lu.as_mut());
        let r = dgecon(lu.as_ref(), 7.0);
        assert!((r - 3.0 / 35.0).abs() < 1e-15);
        assert_eq!(dgecon(lu.as_ref(), 0.0), 0.0);
    }
}
