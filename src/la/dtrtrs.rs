//! DTRTRS: solve a triangular system `op(a) * x = b` in place, after
//! checking the diagonal for exact zeros (singularity).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::{dtrsv::trsv_slice, simd};
use crate::types::{Diag, Trans, Uplo};
use faer::{MatMut, MatRef};

/// DTRTRS: overwrite `b` with the solution of `op(a) * x = b`, `a` square
/// triangular (only the `uplo` triangle is read). With `Diag::NonUnit`, a zero
/// diagonal entry `a(i,i)` gives `Error::Computation { info: i+1 }` and `b`
/// is left unchanged.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dtrtrs(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if diag == Diag::NonUnit {
        if let Some(i) = (0..n).find(|&i| a[(i, i)] == 0.0) {
            return Err(Error::Computation { info: i as i32 + 1, reason: "A is exactly singular" });
        }
    }
    // Reference DTRTRS calls DTRSM: per column, axpys or ordered dots.
    for c in 0..b.ncols() {
        simd::with_mat_col(b.as_mut(), c, |x| trsv_slice(uplo, trans, diag, a, x, false));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_all_forms() {
        let a = mat![[2.0, 1.0, -1.0], [3.0, 4.0, 2.0], [5.0, 6.0, 0.5]];
        let x = mat![[1.0, -2.0], [0.5, 3.0], [2.0, 1.0]];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for trans in [Trans::No, Trans::Yes] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    let t = crate::la::level3::triangle(uplo, diag, a.as_ref());
                    let t = if trans == Trans::Yes { t.transpose().to_owned() } else { t };
                    let mut b: Mat<f64> = &t * &x;
                    dtrtrs(uplo, trans, diag, a.as_ref(), b.as_mut()).unwrap();
                    for i in 0..3 {
                        for j in 0..2 {
                            assert!((b[(i, j)] - x[(i, j)]).abs() < 1e-13);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn singular() {
        let a = mat![[1.0, 2.0], [0.0, 0.0]];
        let mut b = mat![[1.0], [1.0]];
        let e = dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, a.as_ref(), b.as_mut()).unwrap_err();
        assert_eq!(e, Error::Computation { info: 2, reason: "A is exactly singular" });
        assert_eq!(b[(0, 0)], 1.0);
    }
}
