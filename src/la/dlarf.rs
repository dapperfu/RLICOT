//! LAPACK DLARF: apply an elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLARF: `c := H c` (`Side::Left`) or `c := c H` (`Side::Right`, also for
/// `Side::Both`) with `H = I - tau v v^T`. The caller passes the full `v`,
/// including its leading 1.
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    if side == Side::Left {
        assert_eq!(v.nrows(), c.nrows());
        for j in 0..c.ncols() {
            let w: f64 = (0..c.nrows()).map(|i| v[i] * c[(i, j)]).sum();
            for i in 0..c.nrows() {
                c[(i, j)] -= tau * v[i] * w;
            }
        }
    } else {
        assert_eq!(v.nrows(), c.ncols());
        for i in 0..c.nrows() {
            let w: f64 = (0..c.ncols()).map(|j| c[(i, j)] * v[j]).sum();
            for j in 0..c.ncols() {
                c[(i, j)] -= tau * w * v[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn left_and_right() {
        let v = col![1.0, 1.0];
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarf(Side::Left, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[-3.0, -4.0], [-1.0, -2.0]]);
        dlarf(Side::Right, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[4.0, 3.0], [2.0, 1.0]]);
    }
}
