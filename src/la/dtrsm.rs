//! Level 3 BLAS DTRSM: triangular solve with multiple right-hand sides, by faer.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::level3::triangle;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{MatMut, MatRef, Par};

/// DTRSM: overwrite `b` by `x` solving `op(a) x = alpha b` (`Side::Left`) or
/// `x op(a) = alpha b` (`Side::Right`), `a` triangular as given by `uplo` and
/// `diag`; only that triangle of `a` is read (not its diagonal if `Diag::Unit`).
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
    if alpha == 0.0 {
        b.fill(0.0);
        return;
    }
    if alpha != 1.0 {
        for j in 0..b.ncols() {
            for i in 0..b.nrows() {
                b[(i, j)] *= alpha;
            }
        }
    }
    let t = triangle(uplo, diag, a);
    // Effective system eff * y = rhs, with eff = op(a) (left) or op(a)^T (right).
    let transposed = (ta == Trans::Yes) != (side == Side::Right);
    let eff = if transposed { t.as_ref().transpose() } else { t.as_ref() };
    let upper = (uplo == Uplo::Upper) != transposed;
    let rhs = match side {
        Side::Left => {
            assert_eq!(a.nrows(), b.nrows());
            b
        }
        Side::Right => {
            assert_eq!(a.nrows(), b.ncols());
            b.transpose_mut()
        }
        Side::Both => panic!("dtrsm: Side::Both is not a valid side"),
    };
    if upper {
        solve_upper_triangular_in_place(eff, rhs, Par::Seq);
    } else {
        solve_lower_triangular_in_place(eff, rhs, Par::Seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level3::dtrmm;
    use faer::mat;

    #[test]
    fn inverts_dtrmm_all_cases() {
        let a = mat![[2.0, 1.0, -1.0], [9.0, 3.0, 0.5], [4.0, -2.0, 4.0]];
        let b0 = mat![[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0], [0.5, 1.5, -2.0]];
        for side in [Side::Left, Side::Right] {
            for uplo in [Uplo::Upper, Uplo::Lower] {
                for ta in [Trans::No, Trans::Yes] {
                    for diag in [Diag::NonUnit, Diag::Unit] {
                        let mut b = b0.clone();
                        dtrsm(side, uplo, ta, diag, 2.0, a.as_ref(), b.as_mut());
                        dtrmm(side, uplo, ta, diag, 0.5, a.as_ref(), b.as_mut());
                        for i in 0..3 {
                            for j in 0..3 {
                                assert!((b[(i, j)] - b0[(i, j)]).abs() < 1e-12);
                            }
                        }
                    }
                }
            }
        }
    }
}
