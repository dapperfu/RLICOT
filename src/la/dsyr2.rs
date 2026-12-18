//! DSYR2: symmetric rank-2 update of one triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::{ColRef, MatMut};

/// Purpose: `A += alpha (x y^T + y x^T)` on the `uplo` triangle only.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsyr2(uplo: Uplo, alpha: f64, x: ColRef<'_, f64>, y: ColRef<'_, f64>, mut a: MatMut<'_, f64>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    assert_eq!(y.nrows(), n);
    for j in 0..n {
        let (lo, hi) = if uplo == Uplo::Upper { (0, j + 1) } else { (j, n) };
        for i in lo..hi {
            a[(i, j)] += alpha * (x[i] * y[j] + y[i] * x[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn upper() {
        let mut a = mat![[0.0, 0.0], [7.0, 0.0]];
        dsyr2(Uplo::Upper, 1.0, col![1.0, 2.0].as_ref(), col![1.0, 0.0].as_ref(), a.as_mut());
        assert_eq!(a, mat![[2.0, 2.0], [7.0, 0.0]]);
    }
}
