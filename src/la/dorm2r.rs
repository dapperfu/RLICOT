//! DORM2R: apply Q from DGEQR2 (also stands for DORMQR).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{MatMut, MatRef};

/// DORM2R: `c = op(Q) * c` (`Side::Left`) or `c = c * op(Q)` (`Side::Right`),
/// `Q = H(1)...H(k)` with reflector `i` below the diagonal of column `i` of `a`
/// (`k = a.ncols()`, `a.nrows()` = order of Q). The upper triangle of `a` is not referenced.
pub fn dorm2r(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let left = side == Side::Left;
    let nq = if left { c.nrows() } else { c.ncols() };
    let k = a.ncols();
    assert_eq!(a.nrows(), nq);
    assert!(k <= nq && tau.len() >= k);
    let forward = left == (trans == Trans::Yes);
    for s in 0..k {
        let i = if forward { s } else { k - 1 - s };
        let mut v = a.col(i).subrows(i, nq - i).to_owned();
        v[0] = 1.0;
        let sub = if left {
            c.as_mut().subrows_mut(i, nq - i)
        } else {
            c.as_mut().subcols_mut(i, nq - i)
        };
        dlarf(if left { Side::Left } else { Side::Right }, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgeqr2::dgeqr2;
    use faer::{mat, Mat};

    #[test]
    fn qt_a_is_r() {
        let a0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 2];
        dgeqr2(a.as_mut(), &mut tau);
        let mut c = a0.clone();
        dorm2r(Side::Left, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        for j in 0..2 {
            for i in 0..3 {
                let e = if i <= j { a[(i, j)] } else { 0.0 };
                assert!((c[(i, j)] - e).abs() < 1e-12);
            }
        }
        dorm2r(Side::Left, Trans::No, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &a0).norm_max() < 1e-12);
        // C * Q * Q^T = C
        let c0 = Mat::from_fn(2, 3, |i, j| (i + 2 * j) as f64);
        let mut c = c0.clone();
        dorm2r(Side::Right, Trans::No, a.as_ref(), &tau, c.as_mut());
        dorm2r(Side::Right, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &c0).norm_max() < 1e-12);
    }
}
