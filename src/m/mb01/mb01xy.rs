//! MB01XY: `U^T U` or `L L^T` overwriting the triangular factor (SSS-MB01XY).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level3::{dsyrk, triangle};
use crate::types::{Diag, Trans, Uplo};
use faer::MatMut;

/// MB01XY: with `Uplo::Upper` replace the upper triangle `U` of square `a` by
/// the upper triangle of `U^T U`; with `Uplo::Lower` replace `L` by the lower
/// triangle of `L L^T`. The other strict triangle is not referenced.
pub fn mb01xy(uplo: Uplo, mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let t = triangle(uplo, Diag::NonUnit, a.as_ref());
    // U^T U = op(U)·op(U)^T with op = transpose; L L^T with op = identity.
    let trans = if uplo == Uplo::Upper { Trans::Yes } else { Trans::No };
    dsyrk(uplo, trans, 1.0, t.as_ref(), 0.0, a.as_mut());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn gram() {
        let a = mat![[1.0, 2.0, 3.0], [7.0, 4.0, 5.0], [7.0, 7.0, 6.0]];
        let u = triangle(Uplo::Upper, Diag::NonUnit, a.as_ref());
        let exp: Mat<f64> = u.transpose() * &u;
        let mut x = a.clone();
        mb01xy(Uplo::Upper, x.as_mut()).unwrap();
        for j in 0..3 {
            for i in 0..3 {
                assert_eq!(x[(i, j)], if i <= j { exp[(i, j)] } else { 7.0 });
            }
        }
        let l = triangle(Uplo::Lower, Diag::NonUnit, a.as_ref());
        let exp: Mat<f64> = &l * l.transpose();
        let mut x = a.clone();
        mb01xy(Uplo::Lower, x.as_mut()).unwrap();
        assert_eq!(x[(2, 0)], exp[(2, 0)]);
        assert_eq!(x[(0, 2)], 3.0);
    }
}
