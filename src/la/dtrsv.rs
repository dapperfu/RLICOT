//! DTRSV: triangular solve with one right-hand side.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::simd;
use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, MatRef};

/// DTRSV: `x := op(a)^{-1} x` for triangular `a` (only the `uplo` triangle
/// is read). No singularity test is made, as in reference BLAS.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dtrsv(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, x: ColMut<'_, f64>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    simd::with_col_mut(x, |x| trsv_slice(uplo, trans, diag, a, x, true));
}

/// Substitution on a contiguous `x` in the reference-BLAS loop order:
/// column axpys for `Trans::No`, ordered column dots for `Trans::Yes`.
/// `lower_trans_desc` picks DTRSV's descending inner order for (Lower, Yes);
/// DTRSM sums that case ascending.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub(crate) fn trsv_slice(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, x: &mut [f64], lower_trans_desc: bool) {
    let n = x.len();
    let unit = diag == Diag::Unit;
    match (uplo, trans) {
        (Uplo::Upper, Trans::No) => {
            for j in (0..n).rev() {
                if x[j] != 0.0 {
                    let col = simd::mat_col(a, j);
                    if !unit {
                        x[j] /= col[j];
                    }
                    simd::axpy(-x[j], &col[..j], &mut x[..j]);
                }
            }
        }
        (Uplo::Lower, Trans::No) => {
            for j in 0..n {
                if x[j] != 0.0 {
                    let col = simd::mat_col(a, j);
                    if !unit {
                        x[j] /= col[j];
                    }
                    let (head, tail) = x.split_at_mut(j + 1);
                    simd::axpy(-head[j], &col[j + 1..], tail);
                }
            }
        }
        (Uplo::Upper, _) => {
            for j in 0..n {
                let col = simd::mat_col(a, j);
                let mut t = x[j];
                for (ai, xi) in col[..j].iter().zip(&x[..j]) {
                    t -= ai * xi;
                }
                x[j] = if unit { t } else { t / col[j] };
            }
        }
        (Uplo::Lower, _) => {
            for j in (0..n).rev() {
                let col = simd::mat_col(a, j);
                let mut t = x[j];
                let pairs = col[j + 1..].iter().zip(&x[j + 1..]);
                if lower_trans_desc {
                    for (ai, xi) in pairs.rev() {
                        t -= ai * xi;
                    }
                } else {
                    for (ai, xi) in pairs {
                        t -= ai * xi;
                    }
                }
                x[j] = if unit { t } else { t / col[j] };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level2::dtrmv;
    use faer::{col, mat};

    #[test]
    fn inverts_trmv() {
        let a = mat![[2.0, 1.0, 3.0], [99.0, 4.0, 5.0], [7.0, 99.0, 8.0]];
        let x0 = col![1.0, -2.0, 3.0];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for trans in [Trans::No, Trans::Yes] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    let mut x = x0.clone();
                    dtrmv(uplo, trans, diag, a.as_ref(), x.as_mut());
                    dtrsv(uplo, trans, diag, a.as_ref(), x.as_mut());
                    for i in 0..3 {
                        assert!((x[i] - x0[i]).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
