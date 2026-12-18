//! DTRCON: reciprocal condition number of a triangular matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// Matrix norm selector for DTRCON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// 1-norm (NORM = '1' or 'O').
    One,
    /// Infinity norm (NORM = 'I').
    Inf,
}

/// DTRCON: estimate `1 / (||A|| ||A^{-1}||)` in the chosen norm for the
/// triangular `a` (only the `uplo` triangle is read). `||A^{-1}||` is
/// estimated with DLACN2. The triangular solves use DTRSV; reference LAPACK
/// uses DLATRS, which agrees with it except when the solve would overflow.
pub fn dtrcon(norm: Norm, uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    if n == 0 {
        return 1.0;
    }
    let in_tri = |i: usize, j: usize| if uplo == Uplo::Upper { i <= j } else { i >= j };
    let el = |i: usize, j: usize| {
        if i == j && diag == Diag::Unit {
            1.0
        } else if in_tri(i, j) {
            a[(i, j)].abs()
        } else {
            0.0
        }
    };
    // DLANTR.
    let anorm = match norm {
        Norm::One => (0..n).map(|j| (0..n).map(|i| el(i, j)).sum::<f64>()).fold(0.0, f64::max),
        Norm::Inf => (0..n).map(|i| (0..n).map(|j| el(i, j)).sum::<f64>()).fold(0.0, f64::max),
    };
    if !(anorm > 0.0) {
        return 0.0;
    }
    // For the infinity norm, estimate ||A^{-T}||_1 instead.
    let ainvnm = dlacn2(n, |t, x| {
        let t = match (norm, t) {
            (Norm::One, t) => t,
            (Norm::Inf, Trans::No) => Trans::Yes,
            (Norm::Inf, Trans::Yes) => Trans::No,
        };
        dtrsv(uplo, t, diag, a, x);
    });
    if ainvnm != 0.0 && ainvnm.is_finite() {
        (1.0 / anorm) / ainvnm
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_and_singular() {
        let a = mat![[2.0, 0.0], [99.0, 0.5]];
        assert_eq!(dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, a.as_ref()), 0.25);
        assert_eq!(dtrcon(Norm::Inf, Uplo::Upper, Diag::Unit, a.as_ref()), 1.0);
        let s = mat![[1.0, 1.0], [0.0, 0.0]];
        assert_eq!(dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, s.as_ref()), 0.0);
        // [[1, 0], [-3, 1]]: ||A||_1 = 4, A^{-1} = [[1, 0], [3, 1]] with norm 4.
        let l = mat![[1.0, 7.0], [-3.0, 1.0]];
        assert_eq!(dtrcon(Norm::One, Uplo::Lower, Diag::NonUnit, l.as_ref()), 1.0 / 16.0);
        assert_eq!(dtrcon(Norm::Inf, Uplo::Lower, Diag::NonUnit, l.as_ref()), 1.0 / 16.0);
    }
}
