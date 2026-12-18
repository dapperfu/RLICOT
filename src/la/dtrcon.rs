//! DTRCON: reciprocal 1-norm condition estimate of a triangular matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlacn2::dlacn2;
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::{Col, MatRef};

/// DTRCON with NORM = '1': estimate `1 / (||A||_1 ||A^{-1}||_1)` for the
/// `uplo` triangle of square `a`. Returns 1 for `n = 0` and 0 when `A` is
/// zero or its inverse norm is not finite. The DLATRS overflow-guarded
/// solves are replaced by DTRSV; a non-finite solve gives RCOND = 0, which
/// is what DLATRS scaling reports for such matrices.
pub fn dtrcon(uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    if n == 0 {
        return 1.0;
    }
    // DLANTR '1': maximum column sum of the triangle.
    let mut anorm = 0.0f64;
    for j in 0..n {
        let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..n };
        let mut s: f64 = rows.filter(|&i| !(diag == Diag::Unit && i == j)).map(|i| a[(i, j)].abs()).sum();
        if diag == Diag::Unit {
            s += 1.0;
        }
        anorm = anorm.max(s);
    }
    if !(anorm > 0.0) {
        return 0.0;
    }
    let mut finite = true;
    let ainvnm = dlacn2(n, |x, t| {
        let mut c = Col::from_fn(n, |i| x[i]);
        dtrsv(uplo, if t { Trans::Yes } else { Trans::No }, diag, a, c.as_mut());
        for i in 0..n {
            finite &= c[i].is_finite();
            x[i] = if c[i].is_finite() { c[i] } else { 0.0 };
        }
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
    fn condition() {
        let a = mat![[2.0, 0.0], [9.0, 4.0]];
        // Upper triangle is diag(2, 4): rcond = (1/4) / (1/2) = 0.5.
        assert_eq!(dtrcon(Uplo::Upper, Diag::NonUnit, a.as_ref()), 0.5);
        let l = mat![[1.0, 0.0], [1e-3, 1.0]];
        let r = dtrcon(Uplo::Lower, Diag::NonUnit, l.as_ref());
        // The estimate is a lower bound on the inverse norm 1.001.
        assert!(r >= 1.0 / (1.001 * 1.001) && r < 1.0);
        let s = mat![[1.0, 1.0], [0.0, 0.0]];
        assert_eq!(dtrcon(Uplo::Upper, Diag::NonUnit, s.as_ref()), 0.0);
        assert_eq!(dtrcon(Uplo::Upper, Diag::NonUnit, faer::Mat::<f64>::zeros(0, 0).as_ref()), 1.0);
    }
}
