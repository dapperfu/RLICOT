//! DGECON: reciprocal 1-norm condition number estimate from an LU factorization.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use crate::la::dlacn2::{dlacn2, idamax};
use crate::la::dlatrs::dlatrs;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// DGECON (NORM = '1'): estimate `1 / (anorm ||A^{-1}||_1)` with `lu` from
/// `dgetrf` and `anorm = ||A||_1` of the original matrix.
pub fn dgecon(lu: MatRef<'_, f64>, anorm: f64) -> f64 {
    let n = lu.nrows();
    if n == 0 {
        return 1.0;
    }
    if !(anorm > 0.0) {
        return 0.0;
    }
    let smlnum = SAFE_MIN;
    let ainvnm = dlacn2(n, |x, kase| {
        let (sl, su) = if kase == 1 {
            let sl = dlatrs(Uplo::Lower, Trans::No, Diag::Unit, lu, x);
            (sl, dlatrs(Uplo::Upper, Trans::No, Diag::NonUnit, lu, x))
        } else {
            let su = dlatrs(Uplo::Upper, Trans::Yes, Diag::NonUnit, lu, x);
            (dlatrs(Uplo::Lower, Trans::Yes, Diag::Unit, lu, x), su)
        };
        let scale = sl * su;
        if scale != 1.0 {
            let xn = x[idamax(x)].abs();
            if scale < xn * smlnum || scale == 0.0 {
                return false;
            }
            x.iter_mut().for_each(|v| *v /= scale);
        }
        true
    });
    match ainvnm {
        Some(v) if v != 0.0 => (1.0 / v) / anorm,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn two_by_two() {
        // A = [[1,2],[4,3]], ||A||_1 = 5, A^-1 = [[-3,2],[4,-1]]/5, ||A^-1||_1 = 7/5.
        let mut lu = mat![[1.0, 2.0], [4.0, 3.0]];
        dgetrf(lu.as_mut());
        assert!((dgecon(lu.as_ref(), 5.0) - 1.0 / 7.0).abs() < 1e-15);
    }
}
