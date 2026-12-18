//! DLARF: apply an elementary reflector `H = I - tau v v^T` to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLARF: `C <- H C` (`Side::Left`, `v` has `C.nrows()` entries) or
/// `C <- C H` (`Side::Right`, `v` has `C.ncols()` entries). `tau = 0` leaves
/// C untouched. `Side::Both` is treated as `Left`.
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    if side == Side::Right {
        assert_eq!(v.nrows(), n);
        for i in 0..m {
            let mut w = 0.0;
            for j in 0..n {
                w += c[(i, j)] * v[j];
            }
            let w = tau * w;
            for j in 0..n {
                c[(i, j)] -= w * v[j];
            }
        }
    } else {
        assert_eq!(v.nrows(), m);
        for j in 0..n {
            let mut w = 0.0;
            for i in 0..m {
                w += c[(i, j)] * v[i];
            }
            let w = tau * w;
            for i in 0..m {
                c[(i, j)] -= w * v[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn left_right() {
        let v = col![1.0, 2.0];
        let tau = 0.4;
        let h = mat![[1.0 - tau, -2.0 * tau], [-2.0 * tau, 1.0 - 4.0 * tau]];
        let c = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut l = c.clone();
        dlarf(Side::Left, v.as_ref(), tau, l.as_mut());
        let el: Mat<f64> = &h * &c;
        let mut r = c.clone();
        dlarf(Side::Right, v.as_ref(), tau, r.as_mut());
        let er: Mat<f64> = &c * &h;
        for i in 0..2 {
            for j in 0..2 {
                assert!((l[(i, j)] - el[(i, j)]).abs() < 1e-14);
                assert!((r[(i, j)] - er[(i, j)]).abs() < 1e-14);
            }
        }
    }
}
