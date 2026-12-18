//! MB01RU: `R := alpha*R + beta*op(A)*X*op(A)^T` for symmetric `R`, `X` (SSS-MB01RU).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level3::{dgemm, update_triangle};
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// MB01RU: update the `uplo` triangle of `m x m` `r` with
/// `alpha*R + beta*op(A)*X*op(A)^T`, where only the `uplo` triangle of the
/// symmetric `n x n` `x` is read. `beta == 0` reads neither `a` nor `x`;
/// with also `alpha == 0`, `r` is not read.
pub fn mb01ru(
    uplo: Uplo,
    trans: Trans,
    alpha: f64,
    beta: f64,
    r: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
) -> Result<()> {
    let m = r.nrows();
    if r.ncols() != m {
        return Err(Error::IllegalArgument("R"));
    }
    let opa = if trans == Trans::Yes { a.transpose() } else { a };
    let n = opa.ncols();
    if opa.nrows() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if x.nrows() != n || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    let beta = if n == 0 { 0.0 } else { beta };
    let mut p = Mat::<f64>::zeros(m, m);
    if beta != 0.0 {
        let xs = Mat::from_fn(n, n, |i, j| {
            if (uplo == Uplo::Upper) == (i <= j) { x[(i, j)] } else { x[(j, i)] }
        });
        let mut t = Mat::<f64>::zeros(m, n);
        dgemm(Trans::No, Trans::No, 1.0, opa, xs.as_ref(), 0.0, t.as_mut());
        dgemm(Trans::No, Trans::Yes, 1.0, t.as_ref(), opa, 0.0, p.as_mut());
    }
    update_triangle(uplo, beta, p.as_ref(), alpha, r);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn formula() {
        let a = mat![[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]]; // 3 x 2
        let x = mat![[2.0, 1.0], [99.0, 3.0]]; // upper triangle used
        let xs = mat![[2.0, 1.0], [1.0, 3.0]];
        let exp: Mat<f64> = &a * &xs * a.transpose();
        let mut r = Mat::from_fn(3, 3, |_, _| 1.0);
        mb01ru(Uplo::Upper, Trans::No, 2.0, 0.5, r.as_mut(), a.as_ref(), x.as_ref()).unwrap();
        for j in 0..3 {
            for i in 0..3 {
                let want = if i <= j { 2.0 + 0.5 * exp[(i, j)] } else { 1.0 };
                assert!((r[(i, j)] - want).abs() < 1e-13);
            }
        }
        let at = a.transpose().to_owned();
        let mut r2 = Mat::<f64>::zeros(3, 3);
        mb01ru(Uplo::Lower, Trans::Yes, 0.0, 1.0, r2.as_mut(), at.as_ref(), x.transpose()).unwrap();
        assert!((r2[(2, 0)] - exp[(2, 0)]).abs() < 1e-13);
    }
}
