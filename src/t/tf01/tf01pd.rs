//! TF01PD: block Toeplitz expansion of a multivariable parameter sequence (SSS-TF01PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{MatMut, MatRef};

/// TF01PD: build the `nh1*nr x nh2*nc` block Toeplitz matrix `t` whose block
/// `(i, j)` (0-based) is `M(nc - j + i)`, where `h` (`nh1 x (nr+nc-1)*nh2` at
/// least) stores `M(k)` in columns `(k-1)*nh2 .. k*nh2`. `nh1 = h.nrows()`.
///
/// Purpose: Port of SLICOT TF01PD.
/// Reference: Req: SSS-TF01PD, plans/20261218_173616_complete-slicot-port.md
pub fn tf01pd(nh2: usize, nr: usize, nc: usize, h: MatRef<'_, f64>, mut t: MatMut<'_, f64>) -> Result<()> {
    let nh1 = h.nrows();
    if t.nrows() != nh1 * nr || t.ncols() != nh2 * nc {
        return Err(Error::IllegalArgument("T"));
    }
    if nr * nc > 0 && h.ncols() < (nr + nc - 1) * nh2 {
        return Err(Error::IllegalArgument("H"));
    }
    for bi in 0..nr {
        for bj in 0..nc {
            t.as_mut()
                .submatrix_mut(bi * nh1, bj * nh2, nh1, nh2)
                .copy_from(h.submatrix(0, (nc - 1 - bj + bi) * nh2, nh1, nh2));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn toeplitz() {
        let h = mat![[1.0, 2.0, 3.0, 4.0]];
        let mut t = faer::Mat::<f64>::zeros(2, 3);
        tf01pd(1, 2, 3, h.as_ref(), t.as_mut()).unwrap();
        assert_eq!(t, mat![[3.0, 2.0, 1.0], [4.0, 3.0, 2.0]]);
        let mut t = faer::Mat::<f64>::zeros(3, 3);
        assert!(tf01pd(1, 3, 3, h.as_ref(), t.as_mut()).is_err());
    }
}
