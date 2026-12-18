//! DLARZ: apply an RZ elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// Purpose: DLARZ: `c = H c` (`Side::Left`) or `c = c H` (`Side::Right`) with
/// `H = I - tau u u'`, `u = [1; 0 ... 0; v]` and `v` of length l placed in the
/// last l rows (left) or columns (right) of `c`.
/// Rationale: The zero block of u is skipped, as in LAPACK.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarz(side: Side, v: ColRef<'_, f64>, tau: f64, c: MatMut<'_, f64>) {
    let mut c = match side {
        Side::Left => c.transpose_mut(),
        Side::Right => c,
        Side::Both => panic!("dlarz: Side::Both is not a valid side"),
    };
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    let l = v.nrows();
    let off = n - l;
    for i in 0..m {
        let mut w = c[(i, 0)];
        for k in 0..l {
            w += c[(i, off + k)] * v[k];
        }
        c[(i, 0)] -= tau * w;
        for k in 0..l {
            c[(i, off + k)] -= tau * w * v[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn matches_dense_reflector() {
        let v = col![0.5];
        let tau = 1.6;
        let u = [1.0, 0.0, 0.5];
        let h = Mat::from_fn(3, 3, |i, j| (if i == j { 1.0 } else { 0.0 }) - tau * u[i] * u[j]);
        let c0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut c = c0.clone();
        dlarz(Side::Left, v.as_ref(), tau, c.as_mut());
        assert!((&c - &h * &c0).norm_max() < 1e-14);
        let mut c = c0.clone();
        dlarz(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-14);
    }
}
