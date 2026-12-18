//! DTRCON: reciprocal condition number estimate of a triangular matrix in the
//! 1-norm. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dtrsv::dtrsv;
use crate::la::level3::triangle;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// DTRCON with NORM = '1': `1 / (||A||_1 * est(||A^-1||_1))` for the `uplo`
/// triangle of square `a`. Returns 1 for `n = 0` and 0 for an exactly
/// singular or overflowing inverse.
/// Rationale: the solves use DTRSV instead of the scaled DLATRS; without
/// overflow both give the same vectors, and overflow is reported as RCOND = 0,
/// which is what DLATRS's scale factor leads to.
pub fn dtrcon(uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    if n == 0 {
        return 1.0;
    }
    let t = triangle(uplo, diag, a);
    let anorm = (0..n).map(|j| (0..n).map(|i| t[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
    if !(anorm > 0.0) || (0..n).any(|i| t[(i, i)] == 0.0) {
        return 0.0;
    }
    let ainvnm = dlacn2(n, |x, tr| {
        dtrsv(uplo, if tr { Trans::Yes } else { Trans::No }, diag, a, x.as_mut());
    });
    if ainvnm.is_finite() && ainvnm != 0.0 { (1.0 / anorm) / ainvnm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn estimates() {
        let a = mat![[2.0, 1.0], [99.0, 4.0]];
        // A = [2 1; 0 4], inv = [0.5 -0.125; 0 0.25]: norms 5 and 0.5.
        assert!((dtrcon(Uplo::Upper, Diag::NonUnit, a.as_ref()) - 0.4).abs() < 1e-15);
        let s = mat![[1.0, 0.0], [5.0, 0.0]];
        assert_eq!(dtrcon(Uplo::Lower, Diag::NonUnit, s.as_ref()), 0.0);
        assert_eq!(dtrcon(Uplo::Lower, Diag::Unit, s.as_ref()), 1.0 / 36.0);
    }
}
