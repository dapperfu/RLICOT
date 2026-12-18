//! DORMQL: multiply by the orthogonal matrix of a QL factorization (DORM2L order).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{MatMut, MatRef};

/// DORMQL: `c = op(Q) c` (`Side::Left`) or `c = c op(Q)` (`Side::Right`) with
/// `Q = H(k) ... H(1)` as returned by `dgeqlf` in `a` (nq-by-k, nq the order
/// of Q) and `tau`.
pub fn dormql(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let k = tau.len();
    let nq = a.nrows();
    let left = side == Side::Left;
    assert_eq!(nq, if left { c.nrows() } else { c.ncols() });
    let forward = left == (trans == Trans::No);
    let order: Vec<usize> = if forward { (0..k).collect() } else { (0..k).rev().collect() };
    for i in order {
        let r = nq - k + i;
        let mut v = a.col(i).subrows(0, r + 1).to_owned();
        v[r] = 1.0;
        let sub = if left {
            c.as_mut().subrows_mut(0, r + 1)
        } else {
            c.as_mut().subcols_mut(0, r + 1)
        };
        dlarf(side, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgeqlf::dgeqlf;
    use faer::{Mat, mat};

    #[test]
    fn qt_a_is_l() {
        let a0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let mut a = a0.clone();
        let tau = dgeqlf(a.as_mut());
        let mut c = a0.clone();
        dormql(Side::Left, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        assert!(c[(0, 0)].abs() < 1e-13 && c[(0, 1)].abs() < 1e-13 && c[(1, 1)].abs() < 1e-13);
        assert!((c[(2, 1)] - a[(2, 1)]).abs() < 1e-13);
        dormql(Side::Left, Trans::No, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &a0).norm_max() < 1e-13);
        let mut d = Mat::<f64>::identity(3, 3);
        dormql(Side::Right, Trans::No, a.as_ref(), &tau, d.as_mut());
        let mut e = Mat::<f64>::identity(3, 3);
        dormql(Side::Left, Trans::No, a.as_ref(), &tau, e.as_mut());
        assert!((&d - &e).norm_max() < 1e-13);
    }
}
