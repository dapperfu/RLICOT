//! DTRSM: triangular solve with multiple right-hand sides (Level 3 BLAS).
//! Only the `uplo` triangle of `a` is read; with `Diag::Unit` its diagonal is not referenced.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::{dtrsv::trsv_slice, simd};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// DTRSM: overwrite `b` with `alpha * inv(op(a)) * b` (`Side::Left`) or
/// `alpha * b * inv(op(a))` (`Side::Right`). No singularity test is made.
/// Reference: plans/20261219_184953_simd-vectorization.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dtrsm(
    side: Side,
    uplo: Uplo,
    ta: Trans,
    diag: Diag,
    alpha: f64,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
) {
    assert_eq!(a.nrows(), a.ncols());
    /* Strided operands are copied once per call, so the column solves below
     * borrow slices instead of copying every column of A and B. */
    let a_owned;
    let a = if a.row_stride() == 1 {
        a
    } else {
        a_owned = a.to_owned();
        a_owned.as_ref()
    };
    if side == Side::Left && b.row_stride() != 1 && alpha != 0.0 {
        let mut w = b.as_ref().to_owned();
        dtrsm(side, uplo, ta, diag, alpha, a, w.as_mut());
        b.copy_from(&w);
        return;
    }
    if alpha == 0.0 {
        b.fill(0.0);
        return;
    }
    if alpha != 1.0 {
        for j in 0..b.ncols() {
            simd::with_mat_col(b.as_mut(), j, |c| simd::scal(alpha, c));
        }
    }
    match side {
        Side::Left => {
            assert_eq!(a.nrows(), b.nrows());
            for c in 0..b.ncols() {
                simd::with_mat_col(b.as_mut(), c, |x| trsv_slice(uplo, ta, diag, a, x, false));
            }
        }
        Side::Right => {
            // x * op(a) = b  <=>  op(a)^T x^T = b^T; rows of b are strided, so
            // each is solved in one reused buffer.
            assert_eq!(a.nrows(), b.ncols());
            let tt = if ta == Trans::No { Trans::Yes } else { Trans::No };
            let mut x = vec![0.0; b.ncols()];
            for r in 0..b.nrows() {
                for (j, v) in x.iter_mut().enumerate() {
                    *v = b[(r, j)];
                }
                trsv_slice(uplo, tt, diag, a, &mut x, false);
                for (j, v) in x.iter().enumerate() {
                    b[(r, j)] = *v;
                }
            }
        }
        Side::Both => panic!("dtrsm: Side::Both is not a valid side"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level3::dtrmm;
    use faer::{mat, Mat};

    #[test]
    fn inverts_dtrmm_all_modes() {
        let a = mat![[2.0, 1.0, -1.0], [0.5, 3.0, 2.0], [1.0, -2.0, 4.0]];
        let b0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        for side in [Side::Left, Side::Right] {
            for uplo in [Uplo::Upper, Uplo::Lower] {
                for ta in [Trans::No, Trans::Yes] {
                    for diag in [Diag::NonUnit, Diag::Unit] {
                        let mut b = b0.clone();
                        dtrsm(side, uplo, ta, diag, 2.0, a.as_ref(), b.as_mut());
                        dtrmm(side, uplo, ta, diag, 0.5, a.as_ref(), b.as_mut());
                        let d: Mat<f64> = &b - &b0;
                        assert!(d.norm_max() < 1e-12, "{side:?} {uplo:?} {ta:?} {diag:?}");
                    }
                }
            }
        }
    }
}
