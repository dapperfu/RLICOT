//! NF01BX: `x := (J'*J + c*I)*x` for a full `m x n` Jacobian `J` (SSS-NF01BX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::types::Trans;
use faer::{Col, ColMut, MatRef};

/// NF01BX: overwrite `x` (length `n`) with `(J'*J + c*I)*x`, where `j` is
/// `m x n` (`m = IPAR(1)`, `c = DPAR(1)`). With `m == 0`, `x := c*x`.
/// Reference: Req: SSS-NF01BX, plans/20261218_173616_complete-slicot-port.md
pub fn nf01bx(c: f64, j: MatRef<'_, f64>, mut x: ColMut<'_, f64>) -> Result<()> {
    let (m, n) = (j.nrows(), j.ncols());
    if x.nrows() != n {
        return Err(Error::IllegalArgument("X"));
    }
    if n == 0 {
        return Ok(());
    }
    if m == 0 {
        for i in 0..n {
            x[i] *= c;
        }
        return Ok(());
    }
    let mut w = Col::<f64>::zeros(m);
    dgemv(Trans::No, 1.0, j, x.as_ref(), 0.0, w.as_mut());
    dgemv(Trans::Yes, 1.0, j, w.as_ref(), c, x.as_mut());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn formula() {
        let j = mat![[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]];
        let x0 = col![1.0, -2.0];
        let mut x = x0.clone();
        nf01bx(0.5, j.as_ref(), x.as_mut()).unwrap();
        let want = j.transpose() * (&j * &x0) + &x0 * 0.5;
        for i in 0..2 {
            assert!((x[i] - want[i]).abs() < 1e-13);
        }
        let mut y = col![2.0, 3.0];
        nf01bx(2.0, Mat::<f64>::zeros(0, 2).as_ref(), y.as_mut()).unwrap();
        assert_eq!((y[0], y[1]), (4.0, 6.0));
        assert!(nf01bx(1.0, j.as_ref(), Col::<f64>::zeros(3).as_mut()).is_err());
    }
}
