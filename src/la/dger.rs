//! DGER: rank-one update of a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::simd;
use faer::{ColRef, MatMut};

/// DGER: `a += alpha * x * y^T`, one column axpy per nonzero `y[j]`.
/// Reference: plans/20261219_184953_simd-vectorization.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dger(alpha: f64, x: ColRef<'_, f64>, y: ColRef<'_, f64>, mut a: MatMut<'_, f64>) {
    assert_eq!(a.nrows(), x.nrows());
    assert_eq!(a.ncols(), y.nrows());
    let xs = simd::col_slice(x);
    for j in 0..a.ncols() {
        if y[j] != 0.0 {
            let t = alpha * y[j];
            simd::axpy_to_col(t, &xs, a.as_mut().col_mut(j));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn rank_one() {
        let mut a = mat![[1.0, 0.0], [0.0, 1.0]];
        dger(2.0, col![1.0, 2.0].as_ref(), col![3.0, 0.0].as_ref(), a.as_mut());
        assert_eq!(a, mat![[7.0, 0.0], [12.0, 1.0]]);
    }
}
