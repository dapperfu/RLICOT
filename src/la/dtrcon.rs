//! DTRCON: reciprocal 1-norm condition number estimate of a triangular matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use crate::la::dlacn2::{dlacn2, idamax};
use crate::la::dlatrs::dlatrs;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// DTRCON (NORM = '1'): estimate `1 / (||A||_1 ||A^{-1}||_1)` for the
/// `uplo` triangle of square `a` (unit diagonal if `Diag::Unit`).
pub fn dtrcon(uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    if n == 0 {
        return 1.0;
    }
    let smlnum = SAFE_MIN * n as f64;
    let inside = |i: usize, j: usize| if uplo == Uplo::Upper { i < j } else { i > j };
    // DLANTR('1').
    let anorm = (0..n)
        .map(|j| {
            let d = if diag == Diag::Unit { 1.0 } else { a[(j, j)].abs() };
            d + (0..n).filter(|&i| inside(i, j)).map(|i| a[(i, j)].abs()).sum::<f64>()
        })
        .fold(0.0, f64::max);
    if !(anorm > 0.0) {
        return 0.0;
    }
    let ainvnm = dlacn2(n, |x, kase| {
        let t = if kase == 1 { Trans::No } else { Trans::Yes };
        let scale = dlatrs(uplo, t, diag, a, x);
        if scale != 1.0 {
            let xnorm = x[idamax(x)].abs();
            if scale < xnorm * smlnum || scale == 0.0 {
                return false;
            }
            x.iter_mut().for_each(|v| *v /= scale);
        }
        true
    });
    match ainvnm {
        Some(v) if v != 0.0 => (1.0 / anorm) / v,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_and_singular() {
        let a = mat![[2.0, 9.0], [0.0, 0.5]];
        let r = dtrcon(Uplo::Lower, Diag::NonUnit, a.as_ref());
        assert!((r - 0.25).abs() < 1e-15);
        let u = mat![[1.0, 1.0], [0.0, 1.0]];
        // ||U||_1 = 2; as in LAPACK the estimator gives 5/3 for ||U^-1||_1 = 2.
        assert!((dtrcon(Uplo::Upper, Diag::NonUnit, u.as_ref()) - 0.3).abs() < 1e-15);
        let s = mat![[1.0, 0.0], [0.0, 0.0]];
        assert_eq!(dtrcon(Uplo::Upper, Diag::NonUnit, s.as_ref()), 0.0);
    }
}
