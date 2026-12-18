//! DLARF: apply an elementary reflector to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLARF: `c = H c` (`Side::Left`, `v` of length `c.nrows()`) or
/// `c = c H` (`Side::Right`, `v` of length `c.ncols()`), with
/// `H = I - tau v v^T`. `v` is used as given (its first element is not
/// implicitly 1). `Side::Both` is not valid here.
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
                    w += v[i] * c[(i, j)];
                }
                w *= tau;
                for i in 0..c.nrows() {
                    c[(i, j)] -= w * v[i];
                }
            }
        }
        Side::Right => {
            assert_eq!(v.nrows(), c.ncols());
            for i in 0..c.nrows() {
                let mut w = 0.0;
                for j in 0..c.ncols() {
                    w += c[(i, j)] * v[j];
                }
                w *= tau;
                for j in 0..c.ncols() {
                    c[(i, j)] -= w * v[j];
                }
            }
        }
        Side::Both => panic!("dlarf: Side::Both is not valid"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn left_and_right() {
        // H = I - 2 e e^T with e = [1, 0] swaps the sign of row/column 0.
        let v = col![1.0, 0.0];
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarf(Side::Left, v.as_ref(), 2.0, c.as_mut());
        assert_eq!(c, mat![[-1.0, -2.0], [3.0, 4.0]]);
        dlarf(Side::Right, v.as_ref(), 2.0, c.as_mut());
        assert_eq!(c, mat![[1.0, -2.0], [-3.0, 4.0]]);
    }
}
