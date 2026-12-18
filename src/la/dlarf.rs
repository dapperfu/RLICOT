//! DLARF: apply an elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// Purpose: DLARF: `c = H c` (`Side::Left`) or `c = c H` (`Side::Right`) with
/// `H = I - tau v v'`; `v` is the full vector (its unit entry included).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, c: MatMut<'_, f64>) {
    let mut c = match side {
        Side::Left => c.transpose_mut(),
        Side::Right => c,
        Side::Both => panic!("dlarf: Side::Both is not a valid side"),
    };
    if tau == 0.0 {
        return;
    }
    assert_eq!(v.nrows(), c.ncols());
    for i in 0..c.nrows() {
        let mut w = 0.0;
        for k in 0..v.nrows() {
            w += c[(i, k)] * v[k];
        }
        if w != 0.0 {
            for k in 0..v.nrows() {
                c[(i, k)] -= tau * w * v[k];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn matches_dense_reflector() {
        let v = col![1.0, 0.5, -2.0];
        let tau = 0.4;
        let h = Mat::from_fn(3, 3, |i, j| (if i == j { 1.0 } else { 0.0 }) - tau * v[i] * v[j]);
        let c0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let mut c = c0.clone();
        dlarf(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-14);
        let mut d = c0.transpose().to_owned();
        dlarf(Side::Left, v.as_ref(), tau, d.as_mut());
        assert!((&d - &h * c0.transpose()).norm_max() < 1e-14);
    }
}
