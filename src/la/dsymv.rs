//! DSYMV: symmetric matrix-vector product reading one triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::{ColMut, ColRef, MatRef};

/// Purpose: `y = alpha A x + beta y` with `A` symmetric, only the `uplo` triangle read.
/// Assumptions: as in reference BLAS, `beta = 0` does not read `y`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsymv(uplo: Uplo, alpha: f64, a: MatRef<'_, f64>, x: ColRef<'_, f64>, beta: f64, mut y: ColMut<'_, f64>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    assert_eq!(y.nrows(), n);
    for i in 0..n {
        let mut t = 0.0;
        for j in 0..n {
            let v = if (uplo == Uplo::Upper) == (i <= j) { a[(i, j)] } else { a[(j, i)] };
            t += v * x[j];
        }
        y[i] = if beta == 0.0 { alpha * t } else { beta * y[i] + alpha * t };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn triangles() {
        let a = mat![[1.0, 2.0], [9.0, 3.0]];
        let x = col![1.0, 1.0];
        let mut y = col![f64::NAN, f64::NAN];
        dsymv(Uplo::Upper, 1.0, a.as_ref(), x.as_ref(), 0.0, y.as_mut());
        assert_eq!(y, col![3.0, 5.0]);
        let mut y = col![1.0, 1.0];
        dsymv(Uplo::Lower, 1.0, a.as_ref(), x.as_ref(), 2.0, y.as_mut());
        assert_eq!(y, col![12.0, 14.0]);
    }
}
