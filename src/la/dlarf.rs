//! DLARF: apply an elementary reflector to a matrix (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLARF: `C <- H * C` (`Side::Left`) or `C <- C * H` (`Side::Right`) with
/// `H = I - tau * v * v^T`. `v` holds the full vector (its first entry is
/// used as stored). `Side::Both` is treated as `Side::Left`.
/// Purpose: Apply Householder reflectors produced by DLARFG.
/// Rationale: Plain in-order sums, so a row-wise and a column-wise use on
/// transposed data round identically, as the reference BLAS does.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    match side {
        Side::Right => {
            assert_eq!(v.nrows(), n);
            for i in 0..m {
                let w: f64 = (0..n).map(|j| c[(i, j)] * v[j]).sum();
                for j in 0..n {
                    c[(i, j)] -= tau * w * v[j];
                }
            }
        }
        _ => {
            assert_eq!(v.nrows(), m);
            for j in 0..n {
                let w: f64 = (0..m).map(|i| c[(i, j)] * v[i]).sum();
                for i in 0..m {
                    c[(i, j)] -= tau * v[i] * w;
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
    fn left_and_right() {
        let v = col![1.0, 2.0];
        let tau = 0.4;
        let h: Mat<f64> = Mat::<f64>::identity(2, 2) - Mat::<f64>::from_fn(2, 2, |i, j| tau * v[i] * v[j]);
        let c0 = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut c = c0.clone();
        dlarf(Side::Left, v.as_ref(), tau, c.as_mut());
        assert!((&c - &h * &c0).norm_max() < 1e-14);
        let mut c = c0.clone();
        dlarf(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-14);
    }
}
