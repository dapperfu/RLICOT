//! LAPACK DLARF: apply an elementary reflector to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLARF: `c = H c` (`Side::Left`) or `c = c H` (`Side::Right`) with
/// `H = I - tau v v^T`; `v` is used exactly as given (set `v[0] = 1` for a
/// DLARFG reflector).
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    match side {
        Side::Left => {
            assert_eq!(v.nrows(), c.nrows());
            for j in 0..c.ncols() {
                let w: f64 = (0..c.nrows()).map(|i| v[i] * c[(i, j)]).sum();
                for i in 0..c.nrows() {
                    c[(i, j)] -= tau * w * v[i];
                }
            }
        }
        Side::Right => {
            assert_eq!(v.nrows(), c.ncols());
            for i in 0..c.nrows() {
                let w: f64 = (0..c.ncols()).map(|j| c[(i, j)] * v[j]).sum();
                for j in 0..c.ncols() {
                    c[(i, j)] -= tau * w * v[j];
                }
            }
        }
        Side::Both => panic!("dlarf: Side::Both is not a valid side"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn left_and_right() {
        // tau = 2 / (v^T v) makes H an orthogonal reflection.
        let v = col![1.0, 1.0];
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarf(Side::Left, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[-3.0, -4.0], [-1.0, -2.0]]);
        dlarf(Side::Right, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[4.0, 3.0], [2.0, 1.0]]);
    }
}
