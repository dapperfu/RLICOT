//! MB01UD: `B = alpha*op(H)*A` or `B = alpha*A*op(H)` with upper Hessenberg `H` (SSS-MB01UD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::types::{Side, Trans};
use faer::{Mat, MatMut, MatRef};

/// Dense copy of the upper Hessenberg part of the leading `k x k` block of `h`.
pub(crate) fn hessenberg(h: MatRef<'_, f64>, k: usize) -> Result<Mat<f64>> {
    if h.nrows() < k || h.ncols() < k {
        return Err(Error::IllegalArgument("H"));
    }
    Ok(Mat::from_fn(k, k, |i, j| if i <= j + 1 { h[(i, j)] } else { 0.0 }))
}

/// MB01UD: `b = alpha*op(H)*a` (`Side::Left`, `H` is `m x m`) or
/// `b = alpha*a*op(H)` (`Side::Right`, `H` is `n x n`), `a`, `b` are `m x n`.
/// Only the Hessenberg part of `h` is read; `alpha == 0` reads neither `h` nor `a`.
pub fn mb01ud(
    side: Side,
    trans: Trans,
    alpha: f64,
    h: MatRef<'_, f64>,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
) -> Result<()> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.nrows() != m || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if alpha == 0.0 {
        b.fill(0.0);
        return Ok(());
    }
    match side {
        Side::Left => {
            let hd = hessenberg(h, m)?;
            dgemm(trans, Trans::No, alpha, hd.as_ref(), a, 0.0, b);
        }
        Side::Right => {
            let hd = hessenberg(h, n)?;
            dgemm(Trans::No, trans, alpha, a, hd.as_ref(), 0.0, b);
        }
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn products() {
        let h = mat![[1.0, 2.0], [3.0, 4.0]];
        let a = mat![[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]];
        let mut b = Mat::<f64>::zeros(2, 3);
        mb01ud(Side::Left, Trans::Yes, 2.0, h.as_ref(), a.as_ref(), b.as_mut()).unwrap();
        let exp: Mat<f64> = h.transpose() * &a * 2.0;
        assert_eq!(b, exp);
        let h3 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [99.0, 7.0, 8.0]];
        let hd = hessenberg(h3.as_ref(), 3).unwrap();
        mb01ud(Side::Right, Trans::No, 1.0, h3.as_ref(), a.as_ref(), b.as_mut()).unwrap();
        let exp: Mat<f64> = &a * &hd;
        assert_eq!(b, exp);
    }
}
