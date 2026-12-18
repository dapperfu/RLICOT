//! DTRSM: triangular solve with several right-hand sides, column by column
//! through DTRSV. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// DTRSM: `b = alpha * op(a)^-1 * b` (`Side::Left`) or `b = alpha * b * op(a)^-1`
/// (`Side::Right`); only the `uplo` triangle of `a` is read. `Side::Both` is invalid.
pub fn dtrsm(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    alpha: f64,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
) {
    assert!(side != Side::Both);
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
    if side == Side::Left {
        for j in 0..b.ncols() {
            dtrsv(uplo, trans, diag, a, b.as_mut().col_mut(j));
        }
    } else {
        // x * op(a) = row  <=>  op(a)^T * x^T = row^T.
        let t = if trans == Trans::Yes { Trans::No } else { Trans::Yes };
        for i in 0..b.nrows() {
            dtrsv(uplo, t, diag, a, b.as_mut().row_mut(i).transpose_mut());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level3::triangle;
    use faer::{mat, Mat};

    #[test]
    fn solves_both_sides() {
        let a = mat![[2.0, 1.0, 3.0], [7.0, 4.0, 5.0], [8.0, 9.0, 6.0]];
        let b0 = Mat::from_fn(3, 2, |i, j| (i * 2 + j) as f64 - 1.5);
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for trans in [Trans::No, Trans::Yes] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    let t = triangle(uplo, diag, a.as_ref());
                    let op = if trans == Trans::Yes { t.transpose().to_owned() } else { t };
                    let mut x = b0.clone();
                    dtrsm(Side::Left, uplo, trans, diag, 2.0, a.as_ref(), x.as_mut());
                    let r: Mat<f64> = &op * &x - &b0 * 2.0;
                    assert!(r.norm_max() < 1e-12);
                    let c0 = b0.transpose().to_owned();
                    let mut y = c0.clone();
                    dtrsm(Side::Right, uplo, trans, diag, 1.0, a.as_ref(), y.as_mut());
                    let r: Mat<f64> = &y * &op - &c0;
                    assert!(r.norm_max() < 1e-12);
                }
            }
        }
    }
}
