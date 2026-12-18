//! DORMR2: apply Q from DGERQ2.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{MatMut, MatRef};

/// DORMR2: `c = op(Q) * c` (`Side::Left`) or `c = c * op(Q)` (`Side::Right`),
/// `Q = H(1)...H(k)` as returned by DGERQ2 in the rows of `a`
/// (`k = a.nrows()`, `a.ncols()` = order of Q).
pub fn dormr2(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let left = side == Side::Left;
    let nq = if left { c.nrows() } else { c.ncols() };
    let k = a.nrows();
    assert_eq!(a.ncols(), nq);
    assert!(k <= nq && tau.len() >= k);
    let forward = left == (trans == Trans::Yes);
    for s in 0..k {
        let i = if forward { s } else { k - 1 - s };
        let len = nq - k + i + 1;
        let mut v = a.row(i).subcols(0, len).transpose().to_owned();
        v[len - 1] = 1.0;
        let sub = if left {
            c.as_mut().subrows_mut(0, len)
        } else {
            c.as_mut().subcols_mut(0, len)
        };
        dlarf(if left { Side::Left } else { Side::Right }, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgerq2::dgerq2;
    use faer::{mat, Mat};

    #[test]
    fn a_qt_is_r() {
        let a0 = mat![[1.0, 3.0, 5.0], [2.0, 4.0, 7.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 2];
        dgerq2(a.as_mut(), &mut tau);
        let mut c = a0.clone();
        dormr2(Side::Right, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        for j in 0..3 {
            for i in 0..2 {
                let e = if j >= i + 1 { a[(i, j)] } else { 0.0 };
                assert!((c[(i, j)] - e).abs() < 1e-12, "{i} {j}");
            }
        }
        dormr2(Side::Right, Trans::No, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &a0).norm_max() < 1e-12);
        let c0 = Mat::from_fn(3, 2, |i, j| (i + 2 * j) as f64);
        let mut c = c0.clone();
        dormr2(Side::Left, Trans::No, a.as_ref(), &tau, c.as_mut());
        dormr2(Side::Left, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &c0).norm_max() < 1e-12);
    }
}
