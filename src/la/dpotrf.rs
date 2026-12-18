//! DPOTRF: Cholesky factorization of a symmetric positive definite matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Uplo;
use faer::MatMut;

/// DPOTRF: `A = U^T U` (`Uplo::Upper`) or `A = L L^T` (`Uplo::Lower`),
/// reading and overwriting only the `uplo` triangle of square `a`
/// (unblocked DPOTF2 order). If the leading minor of order k is not
/// positive definite, fails with `Error::Computation { info: k }`, leaving
/// the factorization partially computed as LAPACK does.
pub fn dpotrf(uplo: Uplo, mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    // Index into the stored triangle: Upper uses a(k, j), Lower uses a(j, k).
    let at = |a: &MatMut<'_, f64>, k: usize, j: usize| match uplo {
        Uplo::Upper => a[(k, j)],
        Uplo::Lower => a[(j, k)],
    };
    for j in 0..n {
        let mut ajj = at(&a, j, j);
        for k in 0..j {
            let v = at(&a, k, j);
            ajj -= v * v;
        }
        if ajj <= 0.0 || ajj.is_nan() {
            match uplo {
                Uplo::Upper => a[(j, j)] = ajj,
                Uplo::Lower => a[(j, j)] = ajj,
            }
            return Err(Error::Computation { info: (j + 1) as i32, reason: "matrix is not positive definite" });
        }
        let ajj = ajj.sqrt();
        a[(j, j)] = ajj;
        for i in j + 1..n {
            let mut s = at(&a, j, i);
            for k in 0..j {
                s -= at(&a, k, j) * at(&a, k, i);
            }
            match uplo {
                Uplo::Upper => a[(j, i)] = s / ajj,
                Uplo::Lower => a[(i, j)] = s / ajj,
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn factors() {
        let a = mat![[4.0, 2.0, -2.0], [2.0, 10.0, 2.0], [-2.0, 2.0, 6.0]];
        let mut u = a.clone();
        dpotrf(Uplo::Upper, u.as_mut()).unwrap();
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { u[(i, j)] } else { 0.0 });
        let p: Mat<f64> = u.transpose() * &u;
        let mut l = a.clone();
        dpotrf(Uplo::Lower, l.as_mut()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[(i, j)] - a[(i, j)]).abs() < 1e-14);
                if i >= j {
                    assert!((l[(i, j)] - u[(j, i)]).abs() < 1e-14);
                }
            }
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dpotrf(Uplo::Upper, s.as_mut()).unwrap_err(), Error::Computation { info: 2, reason: "matrix is not positive definite" });
    }
}
