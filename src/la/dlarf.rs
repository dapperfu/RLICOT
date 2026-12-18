//! LAPACK DLARF: apply an elementary reflector to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{Col, ColRef, MatMut};

/// DLARF: `c <- H c` (`Side::Left`) or `c <- c H` (`Side::Right`) with
/// `H = I - tau v v^T`. `v` is the full vector (leading 1 included).
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    match side {
        Side::Right => {
            assert_eq!(v.nrows(), n);
            let w = Col::<f64>::from_fn(m, |i| (0..n).map(|j| c[(i, j)] * v[j]).sum());
            for j in 0..n {
                for i in 0..m {
                    c[(i, j)] -= tau * w[i] * v[j];
                }
            }
        }
        _ => {
            assert_eq!(v.nrows(), m);
            let w = Col::<f64>::from_fn(n, |j| (0..m).map(|i| c[(i, j)] * v[i]).sum());
            for j in 0..n {
                for i in 0..m {
                    c[(i, j)] -= tau * v[i] * w[j];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn matches_explicit_reflector() {
        let v = col![1.0, 0.5, -2.0];
        let tau = 0.4;
        let h = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 } - tau * v[i] * v[j]);
        let c0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut c = c0.clone();
        dlarf(Side::Left, v.as_ref(), tau, c.as_mut());
        assert!((&c - &h * &c0).norm_max() < 1e-13);
        let mut c = c0.clone();
        dlarf(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-13);
    }
}
