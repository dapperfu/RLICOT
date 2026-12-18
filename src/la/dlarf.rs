//! LAPACK DLARF: apply an elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLARF: `c = H * c` (`Side::Left`) or `c = c * H` (`Side::Right`) with
/// `H = I - tau * v * v^T`. `v` is the full vector, including its leading
/// element (usually 1). Nothing is done when `tau == 0`. `Side::Both` acts as `Right`.
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    match side {
        Side::Left => {
            assert_eq!(v.nrows(), m);
            for j in 0..n {
                let w: f64 = (0..m).map(|i| c[(i, j)] * v[i]).sum();
                for i in 0..m {
                    c[(i, j)] -= tau * v[i] * w;
                }
            }
        }
        Side::Right | Side::Both => {
            assert_eq!(v.nrows(), n);
            for i in 0..m {
                let w: f64 = (0..n).map(|j| c[(i, j)] * v[j]).sum();
                for j in 0..n {
                    c[(i, j)] -= tau * w * v[j];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Col, Mat};

    #[test]
    fn matches_explicit_reflector() {
        let v = Col::from_fn(3, |i| [1.0, 0.5, -2.0][i]);
        let tau = 0.4;
        let h = Mat::from_fn(3, 3, |i, j| (i == j) as u8 as f64 - tau * v[i] * v[j]);
        let c0 = Mat::from_fn(3, 2, |i, j| (i * 2 + j) as f64 - 1.5);
        let mut c = c0.clone();
        dlarf(Side::Left, v.as_ref(), tau, c.as_mut());
        assert!((&c - &h * &c0).norm_max() < 1e-14);
        let c0 = c0.transpose().to_owned();
        let mut c = c0.clone();
        dlarf(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-14);
    }
}
