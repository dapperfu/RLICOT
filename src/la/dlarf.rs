//! DLARF: apply an elementary reflector to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{Col, ColRef, MatMut};

/// DLARF: `c = H * c` (`Side::Left`) or `c = c * H` (`Side::Right`), with
/// `H = I - tau * v * v^T`. `v` is used as given (callers store the unit entry).
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    match side {
        Side::Left => {
            assert_eq!(v.nrows(), c.nrows());
            for j in 0..c.ncols() {
                let mut w = 0.0;
                for i in 0..c.nrows() {
                    w += c[(i, j)] * v[i];
                }
                let t = tau * w;
                for i in 0..c.nrows() {
                    c[(i, j)] -= t * v[i];
                }
            }
        }
        _ => {
            assert_eq!(v.nrows(), c.ncols());
            let mut w = Col::<f64>::zeros(c.nrows());
            for j in 0..c.ncols() {
                for i in 0..c.nrows() {
                    w[i] += c[(i, j)] * v[j];
                }
            }
            for j in 0..c.ncols() {
                let t = tau * v[j];
                for i in 0..c.nrows() {
                    c[(i, j)] -= w[i] * t;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn both_sides() {
        let v = col![1.0, 1.0];
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarf(Side::Left, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[-3.0, -4.0], [-1.0, -2.0]]);
        dlarf(Side::Right, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[4.0, 3.0], [2.0, 1.0]]);
    }
}
