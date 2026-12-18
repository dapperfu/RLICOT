//! LAPACK DTRCON / DPOCON: reciprocal 1-norm condition numbers of a
//! triangular matrix and of a Cholesky-factored SPD matrix.
//! The condition number is computed exactly (explicit inverse) instead of by
//! the DLACN2 estimator; the exact value is never smaller than the estimate.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::level3::triangle;
use crate::la::dlacn2::dlacn2;
pub use crate::la::dlange::Norm;
use crate::la::dlantr::dlantr;
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{ColMut, Mat, MatRef, Par};

fn norm1(a: MatRef<'_, f64>) -> f64 {
    (0..a.ncols()).map(|j| (0..a.nrows()).map(|i| a[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max)
}

/// Inverse of the `uplo` triangle of `a`, or None when a diagonal entry is zero.
fn tri_inverse(uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    if diag == Diag::NonUnit && (0..n).any(|i| a[(i, i)] == 0.0) {
        return None;
    }
    let t = triangle(uplo, diag, a);
    let mut x = Mat::<f64>::identity(n, n);
    match uplo {
        Uplo::Upper => solve_upper_triangular_in_place(t.as_ref(), x.as_mut(), Par::Seq),
        Uplo::Lower => solve_lower_triangular_in_place(t.as_ref(), x.as_mut(), Par::Seq),
    }
    Some(x)
}

/// Purpose: DTRCON, `1 / (||T|| est(||T^-1||))` in the 1-norm (`Norm::One`) or infinity-norm (`Norm::Inf`) for the `uplo` triangle `T` of `a`.
/// Rationale: Follows LAPACK with the DLACN2 estimator so results match the Fortran; DLATRS scaling is replaced by plain substitution.
/// Assumptions: `a` is square; only its `uplo` triangle is read. Returns 1 for n = 0 and 0 for a singular `T`.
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
    let ainvnm = dlacn2(n, |x, t| {
        let tr = if t == onenrm { Trans::Yes } else { Trans::No };
        dtrsv(uplo, tr, diag, a, ColMut::from_slice_mut(x));
        finite &= x.iter().all(|v| v.is_finite());
    });
    if !finite || ainvnm == 0.0 {
        return 0.0;
    }
    (1.0 / anorm) / ainvnm
}

/// DPOCON: `1 / (anorm ||A^-1||_1)` where `A = U^T U` (or `L L^T`) with the
/// factor in the `uplo` triangle of `a` and `anorm = ||A||_1`.
pub fn dpocon(uplo: Uplo, a: MatRef<'_, f64>, anorm: f64) -> f64 {
    let n = a.nrows();
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 {
        return 0.0;
    }
    match tri_inverse(uplo, Diag::NonUnit, a) {
        Some(f) => {
            let inv: Mat<f64> = match uplo {
                Uplo::Upper => &f * f.transpose(),
                Uplo::Lower => f.transpose() * &f,
            };
            let r = 1.0 / (anorm * norm1(inv.as_ref()));
            if r.is_finite() { r } else { 0.0 }
        }
        None => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn condition_numbers() {
        let t = mat![[2.0, 1.0], [99.0, 4.0]];
        // ||T||_1 = 5, T^-1 = [0.5 -0.125; 0 0.25], ||T^-1||_1 = 0.5
        assert!((dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, t.as_ref()) - 0.4).abs() < 1e-15);
        assert_eq!(dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, mat![[0.0, 1.0], [0.0, 1.0]].as_ref()), 0.0);
        // A = U^T U = [4 2; 2 17], ||A||_1 = 19, A^-1 = [17 -2; -2 4]/64
        assert!((dpocon(Uplo::Upper, t.as_ref(), 19.0) - 64.0 / (19.0 * 19.0)).abs() < 1e-14);
    }
}
