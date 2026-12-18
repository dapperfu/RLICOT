//! DTRSM: triangular solve with multiple right-hand sides (Level 3 BLAS).
//! Only the `uplo` triangle of `a` is read; with `Diag::Unit` its diagonal is not referenced.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// DTRSM: overwrite `b` with `alpha * inv(op(a)) * b` (`Side::Left`) or
/// `alpha * b * inv(op(a))` (`Side::Right`). No singularity test is made.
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
    match side {
        Side::Left => {
            assert_eq!(a.nrows(), b.nrows());
            for c in 0..b.ncols() {
                let x = solve_col(uplo, ta, diag, a, (0..b.nrows()).map(|i| b[(i, c)]).collect());
                for (i, v) in x.into_iter().enumerate() {
                    b[(i, c)] = v;
                }
            }
        }
        Side::Right => {
            // x * op(a) = b  <=>  op(a)^T x^T = b^T.
            assert_eq!(a.nrows(), b.ncols());
            let tt = if ta == Trans::No { Trans::Yes } else { Trans::No };
            for r in 0..b.nrows() {
                let x = solve_col(uplo, tt, diag, a, (0..b.ncols()).map(|j| b[(r, j)]).collect());
                for (j, v) in x.into_iter().enumerate() {
                    b[(r, j)] = v;
                }
            }
        }
        Side::Both => panic!("dtrsm: Side::Both is not a valid side"),
    }
}

/// Solve `op(a) x = rhs` for one vector by substitution.
pub(crate) fn solve_col(uplo: Uplo, ta: Trans, diag: Diag, a: MatRef<'_, f64>, mut x: Vec<f64>) -> Vec<f64> {
    let n = a.nrows();
    let el = |i: usize, j: usize| if ta == Trans::No { a[(i, j)] } else { a[(j, i)] };
    // Effective upper triangle when (Upper, No) or (Lower, Yes).
    let upper = (uplo == Uplo::Upper) == (ta == Trans::No);
    if upper {
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                s -= el(i, j) * x[j];
            }
            x[i] = if diag == Diag::Unit { s } else { s / el(i, i) };
        }
    } else {
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= el(i, j) * x[j];
            }
            x[i] = if diag == Diag::Unit { s } else { s / el(i, i) };
        }
    }
    x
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
