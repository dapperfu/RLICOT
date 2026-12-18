//! MB01RW: congruence transformation of a symmetric matrix (SSS-MB01RW).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// MB01RW: `A := op(Z) * A * op(Z)^T` for symmetric `A`.
///
/// On entry the `uplo` triangle of the leading `n x n` block of `a` holds `A`;
/// on exit the `uplo` triangle of the leading `m x m` block holds the result.
/// `z` is `m x n` (`Trans::No`) or `n x m` (`Trans::Yes`); `a` must be at least
/// `max(m, n)` square. Entries outside the output triangle may change.
pub fn mb01rw(uplo: Uplo, trans: Trans, mut a: MatMut<'_, f64>, z: MatRef<'_, f64>) -> Result<()> {
    let (m, n) = match trans {
        Trans::No => (z.nrows(), z.ncols()),
        Trans::Yes => (z.ncols(), z.nrows()),
    };
    let k = m.max(n);
    if a.nrows() < k || a.ncols() < k {
        return Err(Error::IllegalArgument("A"));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let s = Mat::from_fn(n, n, |i, j| {
        let (p, q) = if (uplo == Uplo::Upper) == (i <= j) { (i, j) } else { (j, i) };
        a[(p, q)]
    });
    let zt = match trans {
        Trans::No => z,
        Trans::Yes => z.transpose(),
    };
    let mut t = Mat::<f64>::zeros(m, n);
    dgemm(Trans::No, Trans::No, 1.0, zt, s.as_ref(), 0.0, t.as_mut());
    let mut r = Mat::<f64>::zeros(m, m);
    dgemm(Trans::No, Trans::Yes, 1.0, t.as_ref(), zt, 0.0, r.as_mut());
    for j in 0..m {
        let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..m };
        for i in rows {
            a[(i, j)] = r[(i, j)];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn congruence() {
        let s = mat![[2.0, 1.0], [1.0, 3.0]];
        let z = mat![[1.0, 2.0], [0.0, 1.0], [1.0, -1.0]]; // 3 x 2
        let exp: Mat<f64> = &z * &s * z.transpose();
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let mut a = Mat::<f64>::zeros(3, 3);
            a.as_mut().submatrix_mut(0, 0, 2, 2).copy_from(&s);
            mb01rw(uplo, Trans::No, a.as_mut(), z.as_ref()).unwrap();
            for j in 0..3 {
                for i in 0..3 {
                    if (uplo == Uplo::Upper) == (i <= j) || i == j {
                        assert!((a[(i, j)] - exp[(i, j)]).abs() < 1e-13);
                    }
                }
            }
        }
        // Trans::Yes with Z^T gives the same.
        let zt = z.transpose().to_owned();
        let mut a = Mat::<f64>::zeros(3, 3);
        a.as_mut().submatrix_mut(0, 0, 2, 2).copy_from(&s);
        mb01rw(Uplo::Upper, Trans::Yes, a.as_mut(), zt.as_ref()).unwrap();
        assert!((a[(0, 2)] - exp[(0, 2)]).abs() < 1e-13);
    }
}
