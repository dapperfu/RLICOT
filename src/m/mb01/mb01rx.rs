//! MB01RX: one triangle of `alpha*R + beta*op(A)*B` or `alpha*R + beta*B*op(A)` (SSS-MB01RX).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level3::{dgemm, update_triangle};
use crate::types::{Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// MB01RX: overwrite the `uplo` triangle of `m x m` `r` with
/// `alpha*R + beta*op(A)*B` (`Side::Left`) or `alpha*R + beta*B*op(A)`
/// (`Side::Right`). When `beta == 0` or the inner dimension is 0, `A` and `B`
/// are not referenced; when also `alpha == 0`, `R` is not read.
pub fn mb01rx(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    alpha: f64,
    beta: f64,
    r: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let m = r.nrows();
    if r.ncols() != m {
        return Err(Error::IllegalArgument("R"));
    }
    let opa = if trans == Trans::Yes { a.transpose() } else { a };
    let (lhs, rhs) = match side {
        Side::Left => (opa, b),
        Side::Right => (b, opa),
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    };
    if lhs.nrows() != m || rhs.ncols() != m || lhs.ncols() != rhs.nrows() {
        return Err(Error::IllegalArgument("A/B"));
    }
    let mut p = Mat::<f64>::zeros(m, m);
    let beta = if lhs.ncols() == 0 { 0.0 } else { beta };
    if beta != 0.0 {
        dgemm(Trans::No, Trans::No, 1.0, lhs, rhs, 0.0, p.as_mut());
    }
    update_triangle(uplo, beta, p.as_ref(), alpha, r);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn products() {
        let a = mat![[1.0, 2.0, 0.0], [3.0, 1.0, 1.0]]; // 2 x 3
        let b = mat![[1.0, 0.0], [2.0, 1.0], [0.0, 4.0]]; // 3 x 2
        let r0 = mat![[1.0, 1.0], [1.0, 1.0]];
        let mut r = r0.clone();
        mb01rx(Side::Left, Uplo::Upper, Trans::No, 2.0, 3.0, r.as_mut(), a.as_ref(), b.as_ref()).unwrap();
        let p: Mat<f64> = &a * &b;
        assert_eq!(r[(0, 1)], 2.0 + 3.0 * p[(0, 1)]);
        assert_eq!(r[(1, 0)], 1.0); // other triangle untouched
        // Right side: B (2x3) * op(A) with op(A) = (b^T)^T = b (3x2).
        let bt = b.transpose().to_owned();
        let mut r = r0.clone();
        mb01rx(Side::Right, Uplo::Lower, Trans::Yes, 0.0, 1.0, r.as_mut(), bt.as_ref(), a.as_ref()).unwrap();
        assert_eq!((r[(0, 0)], r[(1, 0)], r[(1, 1)], r[(0, 1)]), (p[(0, 0)], p[(1, 0)], p[(1, 1)], 1.0));
        let bad = mb01rx(Side::Right, Uplo::Lower, Trans::No, 0.0, 1.0, r.as_mut(), a.as_ref(), a.as_ref());
        assert!(bad.is_err());
        // beta = 0, alpha = 0 sets the triangle to zero without reading R.
        let mut r = mat![[f64::NAN, 5.0], [f64::NAN, f64::NAN]];
        mb01rx(Side::Left, Uplo::Lower, Trans::No, 0.0, 0.0, r.as_mut(), a.as_ref(), b.as_ref()).unwrap();
        assert_eq!((r[(0, 0)], r[(1, 0)], r[(1, 1)], r[(0, 1)]), (0.0, 0.0, 0.0, 5.0));
    }
}
