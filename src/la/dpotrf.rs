//! LAPACK DPOTRF: Cholesky factorization of a symmetric positive definite matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Uplo;
use faer::MatMut;

/// DPOTRF: overwrites the `uplo` triangle of `a` with `U` (`A = U^T U`) or
/// `L` (`A = L L^T`). The other triangle is not referenced. Fails with
/// INFO = k when the leading minor of order k is not positive definite.
pub fn dpotrf(uplo: Uplo, mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    // Work on the upper triangle; for Lower, index the transpose.
    let up = uplo == Uplo::Upper;
    let idx = |i: usize, j: usize| if up { (i, j) } else { (j, i) };
    for j in 0..n {
        let mut ajj = a[idx(j, j)];
        for k in 0..j {
            ajj -= a[idx(k, j)] * a[idx(k, j)];
        }
        if ajj <= 0.0 || ajj.is_nan() {
            a[idx(j, j)] = ajj;
            return Err(Error::Computation { info: j as i32 + 1, reason: "matrix is not positive definite" });
        }
        let ajj = ajj.sqrt();
        a[idx(j, j)] = ajj;
        for i in j + 1..n {
            let mut s = a[idx(j, i)];
            for k in 0..j {
                s -= a[idx(k, j)] * a[idx(k, i)];
            }
            a[idx(j, i)] = s / ajj;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn factors_both_triangles() {
        let a = mat![[4.0, 2.0, 2.0], [2.0, 5.0, 3.0], [2.0, 3.0, 6.0]];
        let mut u = a.clone();
        dpotrf(Uplo::Upper, u.as_mut()).unwrap();
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { u[(i, j)] } else { 0.0 });
        let r: Mat<f64> = u.transpose() * &u;
        assert!((&r - &a).norm_max() < 1e-14);
        let mut l = a.clone();
        dpotrf(Uplo::Lower, l.as_mut()).unwrap();
        assert!((l[(2, 0)] - u[(0, 2)]).abs() < 1e-15);
        let mut bad = mat![[1.0, 2.0], [2.0, 1.0]];
        assert!(matches!(dpotrf(Uplo::Upper, bad.as_mut()), Err(Error::Computation { info: 2, .. })));
    }
}
