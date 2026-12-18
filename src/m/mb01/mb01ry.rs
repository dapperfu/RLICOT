//! MB01RY: one triangle of `alpha*R + beta*op(H)*B` or `alpha*R + beta*B*op(H)`
//! with upper Hessenberg `H` (SSS-MB01RY).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01rx::mb01rx;
use crate::error::{Error, Result};
use crate::types::{Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// MB01RY: as [`mb01rx`] with square `h`, `b` (`m x m`), where only the upper
/// Hessenberg part of `h` (entries `i <= j + 1`) is referenced.
pub fn mb01ry(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    alpha: f64,
    beta: f64,
    r: MatMut<'_, f64>,
    h: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let m = r.nrows();
    if h.nrows() != m || h.ncols() != m {
        return Err(Error::IllegalArgument("H"));
    }
    if b.nrows() != m || b.ncols() != m {
        return Err(Error::IllegalArgument("B"));
    }
    let hd = Mat::from_fn(m, m, |i, j| if i <= j + 1 { h[(i, j)] } else { 0.0 });
    mb01rx(side, uplo, trans, alpha, beta, r, hd.as_ref(), b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn hessenberg_product() {
        let h = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [99.0, 7.0, 8.0]];
        let hd = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        let b = mat![[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [3.0, 0.0, 1.0]];
        for (side, trans) in [(Side::Left, Trans::No), (Side::Left, Trans::Yes), (Side::Right, Trans::No), (Side::Right, Trans::Yes)] {
            let oh = if trans == Trans::Yes { hd.transpose().to_owned() } else { hd.clone() };
            let p: Mat<f64> = if side == Side::Left { &oh * &b } else { &b * &oh };
            let mut r = Mat::<f64>::zeros(3, 3);
            mb01ry(side, Uplo::Upper, trans, 1.0, 2.0, r.as_mut(), h.as_ref(), b.as_ref()).unwrap();
            for j in 0..3 {
                for i in 0..=j {
                    assert_eq!(r[(i, j)], 2.0 * p[(i, j)]);
                }
            }
        }
    }
}
