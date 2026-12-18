//! MB01ZD: triangular times Hessenberg-like product (SSS-MB01ZD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01yd::pattern;
use crate::error::{Error, Result};
use crate::la::level3::dtrmm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// MB01ZD: `H := alpha*op(T)*H` (`Side::Left`) or `H := alpha*H*op(T)`
/// (`Side::Right`). `T` is `uplo` triangular; `H` (`m x n`) is Hessenberg-like
/// with `l` sub- (`Upper`) or superdiagonals (`Lower`); entries beyond are not
/// referenced. With `Trans::No` (or `alpha == 0`) only the pattern of `H` is
/// written; with `Trans::Yes` the product fills `H`, except rows `>= n + l`
/// (`Upper`, `Right`) or columns `>= m + l` (`Lower`, `Left`), left untouched.
pub fn mb01zd(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    l: usize,
    alpha: f64,
    t: MatRef<'_, f64>,
    mut h: MatMut<'_, f64>,
) -> Result<()> {
    let (m, n) = (h.nrows(), h.ncols());
    let k = match side {
        Side::Left => m,
        Side::Right => n,
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    };
    if t.nrows() < k || t.ncols() < k {
        return Err(Error::IllegalArgument("T"));
    }
    let lmax = if uplo == Uplo::Upper { m } else { n }.saturating_sub(1);
    if l > lmax {
        return Err(Error::IllegalArgument("L"));
    }
    let mut p = pattern(uplo, l, h.as_ref());
    dtrmm(side, uplo, trans, diag, alpha, t.submatrix(0, 0, k, k), p.as_mut());
    let in_pattern = |i: usize, j: usize| match uplo {
        Uplo::Upper => i <= j + l,
        Uplo::Lower => j <= i + l,
    };
    for j in 0..n {
        for i in 0..m {
            let write = if trans == Trans::No || alpha == 0.0 {
                in_pattern(i, j)
            } else {
                match (uplo, side) {
                    (Uplo::Upper, Side::Right) => i < n + l,
                    (Uplo::Lower, Side::Left) => j < m + l,
                    _ => true,
                }
            };
            if write {
                h[(i, j)] = p[(i, j)];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level3::triangle;
    use faer::{mat, Mat};

    #[test]
    fn products() {
        let t = mat![[2.0, 1.0, 1.0], [9.0, 3.0, 1.0], [9.0, 9.0, 4.0]];
        let h = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [9.0, 7.0, 8.0]];
        let hp = pattern(Uplo::Upper, 1, h.as_ref());
        for (side, trans) in [(Side::Left, Trans::No), (Side::Left, Trans::Yes), (Side::Right, Trans::No), (Side::Right, Trans::Yes)] {
            let tt = triangle(Uplo::Upper, Diag::NonUnit, t.as_ref());
            let ot = if trans == Trans::Yes { tt.transpose().to_owned() } else { tt };
            let exp: Mat<f64> = if side == Side::Left { &ot * &hp } else { &hp * &ot };
            let mut x = h.clone();
            mb01zd(side, Uplo::Upper, trans, Diag::NonUnit, 1, 1.0, t.as_ref(), x.as_mut()).unwrap();
            for j in 0..3 {
                for i in 0..3 {
                    let want = if trans == Trans::No && i > j + 1 { h[(i, j)] } else { exp[(i, j)] };
                    assert_eq!(x[(i, j)], want, "{side:?} {trans:?} ({i},{j})");
                }
            }
        }
    }
}
