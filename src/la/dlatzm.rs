//! DLATZM: apply `H = I - tau * [1; v] * [1; v]'` to a matrix split into
//! two parts that need not be adjacent. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{Col, ColRef, MatMut};

/// DLATZM: `[c1; c2] = H * [c1; c2]` (`Side::Left`, `c1` is 1-by-n) or
/// `[c1 c2] = [c1 c2] * H` (`Side::Right`, `c1` is m-by-1); `v` has the
/// length of `c2`'s rows (Left) or columns (Right). Does nothing when `tau = 0`.
pub fn dlatzm(side: Side, v: ColRef<'_, f64>, tau: f64, mut c1: MatMut<'_, f64>, mut c2: MatMut<'_, f64>) {
    assert!(side != Side::Both);
    if tau == 0.0 {
        return;
    }
    if side == Side::Left {
        let n = c1.ncols();
        assert!(c1.nrows() == 1 && c2.ncols() == n && c2.nrows() == v.nrows());
        // w = c1' + c2' * v
        let w = Col::<f64>::from_fn(n, |j| c1[(0, j)] + (0..v.nrows()).map(|i| c2[(i, j)] * v[i]).sum::<f64>());
        for j in 0..n {
            c1[(0, j)] -= tau * w[j];
            for i in 0..v.nrows() {
                c2[(i, j)] -= tau * v[i] * w[j];
            }
        }
    } else {
        let m = c1.nrows();
        assert!(c1.ncols() == 1 && c2.nrows() == m && c2.ncols() == v.nrows());
        // w = c1 + c2 * v
        let w = Col::<f64>::from_fn(m, |i| c1[(i, 0)] + (0..v.nrows()).map(|j| c2[(i, j)] * v[j]).sum::<f64>());
        for i in 0..m {
            c1[(i, 0)] -= tau * w[i];
            for j in 0..v.nrows() {
                c2[(i, j)] -= tau * w[i] * v[j];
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
        let v = col![0.5, -2.0];
        let tau = 0.7;
        let u = col![1.0, 0.5, -2.0];
        let h = Mat::<f64>::identity(3, 3) - &u * u.transpose() * tau;
        let c = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let exp: Mat<f64> = &h * &c;
        let mut x = c.clone();
        let (c1, c2) = x.as_mut().split_at_row_mut(1);
        dlatzm(Side::Left, v.as_ref(), tau, c1, c2);
        assert!((&x - &exp).norm_max() < 1e-14);
        let ct = c.transpose().to_owned();
        let exp: Mat<f64> = &ct * &h;
        let mut y = ct.clone();
        let (c1, c2) = y.as_mut().split_at_col_mut(1);
        dlatzm(Side::Right, v.as_ref(), tau, c1, c2);
        assert!((&y - &exp).norm_max() < 1e-14);
    }
}
