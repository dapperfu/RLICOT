//! DSYR2: symmetric rank-2 update of one triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use crate::la::simd;
use faer::{ColRef, MatMut};

/// Purpose: `A += alpha (x y^T + y x^T)` on the `uplo` triangle only.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Reference: plans/20261219_184953_simd-vectorization.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dsyr2(uplo: Uplo, alpha: f64, x: ColRef<'_, f64>, y: ColRef<'_, f64>, mut a: MatMut<'_, f64>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    assert_eq!(y.nrows(), n);
    let (xs, ys) = (simd::col_slice(x), simd::col_slice(y));
    for j in 0..n {
        let (lo, hi) = if uplo == Uplo::Upper { (0, j + 1) } else { (j, n) };
        let (xj, yj) = (xs[j], ys[j]);
        let mut aj = a.as_mut().col_mut(j);
        if let Some(aj) = aj.as_mut().try_as_col_major_mut() {
            for ((ai, &xi), &yi) in aj.as_slice_mut()[lo..hi].iter_mut().zip(&xs[lo..hi]).zip(&ys[lo..hi]) {
                *ai += alpha * (xi * yj + yi * xj);
            }
        } else {
            for i in lo..hi {
                aj[i] += alpha * (xs[i] * yj + ys[i] * xj);
            }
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
