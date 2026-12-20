//! DSYMV: symmetric matrix-vector product using one stored triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use crate::la::simd;
use faer::{ColMut, ColRef, MatRef};

/// DSYMV: `y = alpha * A x + beta * y`, where `A` is symmetric and only the
/// `uplo` triangle of `a` is referenced. Walks stored columns as in the
/// reference BLAS: an axpy for `A[:, j] x[j]` and a dot for the mirrored row.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dsymv(uplo: Uplo, alpha: f64, a: MatRef<'_, f64>, x: ColRef<'_, f64>, beta: f64, mut y: ColMut<'_, f64>) {
    let n = a.nrows();
    let xs = simd::col_slice(x);
    let mut t = vec![0.0; n];
    for j in 0..n {
        let aj = simd::mat_col(a, j);
        let (r, d) = if uplo == Uplo::Upper { (0..j, j) } else { (j + 1..n, j) };
        simd::axpy(xs[j], &aj[r.clone()], &mut t[r.clone()]);
        t[d] += xs[j] * aj[d] + simd::dot(&aj[r.clone()], &xs[r]);
    }
    for i in 0..n {
        y[i] = if beta == 0.0 { alpha * t[i] } else { alpha * t[i] + beta * y[i] };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn uses_one_triangle() {
        let a = mat![[2.0, 1.0], [f64::NAN, 3.0]];
        let mut y = col![1.0, 1.0];
        dsymv(Uplo::Upper, 1.0, a.as_ref(), col![1.0, 2.0].as_ref(), -1.0, y.as_mut());
        assert_eq!(y, col![3.0, 6.0]);
    }
}
