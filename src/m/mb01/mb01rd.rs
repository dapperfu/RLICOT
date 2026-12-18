//! MB01RD: `R := alpha*R + beta*op(A)*X*op(A)^T` for symmetric `R`, `X` (SSS-MB01RD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01ru::mb01ru;
use crate::error::Result;
use crate::types::{Trans, Uplo};
use faer::{MatMut, MatRef};

/// MB01RD: same formula as [`mb01ru`]. Unlike the Fortran routine, `x` is
/// read-only (its diagonal is not halved on exit) and no workspace product
/// is returned.
pub fn mb01rd(
    uplo: Uplo,
    trans: Trans,
    alpha: f64,
    beta: f64,
    r: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
) -> Result<()> {
    mb01ru(uplo, trans, alpha, beta, r, a, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn formula() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let x = mat![[1.0, 0.0], [0.0, 1.0]];
        let mut r = Mat::<f64>::zeros(2, 2);
        mb01rd(Uplo::Upper, Trans::Yes, 0.0, 1.0, r.as_mut(), a.as_ref(), x.as_ref()).unwrap();
        let exp: Mat<f64> = a.transpose() * &a;
        assert_eq!((r[(0, 0)], r[(0, 1)], r[(1, 1)]), (exp[(0, 0)], exp[(0, 1)], exp[(1, 1)]));
    }
}
