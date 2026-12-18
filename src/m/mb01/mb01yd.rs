//! MB01YD: symmetric rank-k update with a banded-pattern factor (SSS-MB01YD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level3::dsyrk;
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Copy of `a` with only the referenced pattern kept: upper triangle plus `l`
/// subdiagonals (`Uplo::Upper`) or lower triangle plus `l` superdiagonals.
pub(crate) fn pattern(uplo: Uplo, l: usize, a: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        let keep = match uplo {
            Uplo::Upper => i <= j + l,
            Uplo::Lower => j <= i + l,
        };
        if keep { a[(i, j)] } else { 0.0 }
    })
}

/// MB01YD: `C := alpha*op(A)*op(A)^T + beta*C` on the `uplo` triangle of
/// `n x n` `c`. `A` has `l` nonzero sub- (`Upper`) or superdiagonals (`Lower`);
/// entries beyond them are not referenced. `alpha == 0` does not read `A`,
/// `beta == 0` does not read `C`.
pub fn mb01yd(
    uplo: Uplo,
    trans: Trans,
    l: usize,
    alpha: f64,
    beta: f64,
    a: MatRef<'_, f64>,
    c: MatMut<'_, f64>,
) -> Result<()> {
    let n = c.nrows();
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let nr = if trans == Trans::No { a.nrows() } else { a.ncols() };
    if nr != n {
        return Err(Error::IllegalArgument("A"));
    }
    let lmax = match uplo {
        Uplo::Upper => a.nrows().saturating_sub(1),
        Uplo::Lower => a.ncols().saturating_sub(1),
    };
    if l > lmax {
        return Err(Error::IllegalArgument("L"));
    }
    let ap = pattern(uplo, l, a);
    dsyrk(uplo, trans, alpha, ap.as_ref(), beta, c);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn rank_k() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [99.0, 7.0, 8.0]];
        let ap = pattern(Uplo::Upper, 1, a.as_ref());
        assert_eq!(ap[(2, 0)], 0.0);
        let exp: Mat<f64> = &ap * ap.transpose();
        let mut c = mat![[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
        mb01yd(Uplo::Upper, Trans::No, 1, 2.0, -1.0, a.as_ref(), c.as_mut()).unwrap();
        assert_eq!(c[(0, 2)], 2.0 * exp[(0, 2)] - 1.0);
        assert_eq!(c[(2, 0)], 1.0);
        assert!(mb01yd(Uplo::Upper, Trans::No, 3, 1.0, 0.0, a.as_ref(), c.as_mut()).is_err());
    }
}
