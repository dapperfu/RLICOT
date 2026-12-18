//! DLARF: apply an elementary reflector to a matrix (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::linalg::matmul::matmul;
use faer::{Accum, Col, ColRef, MatMut, Par};

/// DLARF: `C <- H * C` (`Side::Left`) or `C <- C * H` (`Side::Right`) with
/// `H = I - tau * v * v^T`. `v` holds the full vector (its first entry is
/// used as stored). `Side::Both` is treated as `Side::Left`.
/// Purpose: Apply Householder reflectors produced by DLARFG.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    match side {
        Side::Right => {
            assert_eq!(v.nrows(), c.ncols());
            let mut w = Col::<f64>::zeros(c.nrows());
            matmul(w.as_mut(), Accum::Replace, c.as_ref(), v, 1.0, Par::Seq);
            matmul(c.as_mut(), Accum::Add, w.as_ref(), v.transpose(), -tau, Par::Seq);
        }
        _ => {
            assert_eq!(v.nrows(), c.nrows());
            let mut w = Col::<f64>::zeros(c.ncols());
            matmul(w.as_mut(), Accum::Replace, c.as_ref().transpose(), v, 1.0, Par::Seq);
            matmul(c.as_mut(), Accum::Add, v, w.as_ref().transpose(), -tau, Par::Seq);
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
