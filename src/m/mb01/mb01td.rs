//! MB01TD: product of two upper quasi-triangular matrices of equal structure (SSS-MB01TD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level1::daxpy;
use crate::la::level2::dtrmv;
use crate::types::{Diag, Trans, Uplo};
use faer::{Col, MatMut, MatRef};

/// MB01TD: `b = a * b` for upper quasi-triangular `a` and `b` (1x1 and 2x2
/// diagonal blocks) with the same block structure. Fails with INFO = 1 when
/// the structures differ or `a` has consecutive nonzero subdiagonal entries.
pub fn mb01td(a: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        b[(0, 0)] *= a[(0, 0)];
        return Ok(());
    }
    let bad = Error::Computation { info: 1, reason: "A and B structures differ" };
    for i in 0..n - 1 {
        if a[(i + 1, i)] == 0.0 {
            if b[(i + 1, i)] != 0.0 {
                return Err(bad);
            }
        } else if i < n - 2 && a[(i + 2, i + 1)] != 0.0 {
            return Err(bad);
        }
    }
    let mut work = Col::<f64>::zeros(n);
    for j in 0..n {
        let jmin = (j + 2).min(n);
        let jmnm = jmin.min(n - 1);
        for i in 0..jmnm {
            work[i] = a[(i + 1, i)] * b[(i, j)];
        }
        let sub = a.submatrix(0, 0, jmin, jmin);
        dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, sub, b.as_mut().col_mut(j).subrows_mut(0, jmin));
        daxpy(1.0, work.as_ref().subrows(0, jmnm), b.as_mut().col_mut(j).subrows_mut(1, jmnm));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn product_matches_dense() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 0.0, 7.0]];
        let b = mat![[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 0.0, 2.0]];
        let mut x = b.clone();
        mb01td(a.as_ref(), x.as_mut()).unwrap();
        let exp: Mat<f64> = &a * &b;
        assert_eq!(x, exp);
        let mut x = mat![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]];
        assert!(mb01td(a.as_ref(), x.as_mut()).is_err());
    }
}
