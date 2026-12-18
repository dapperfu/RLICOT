//! LAPACK DORMHR: multiply by the orthogonal matrix from DGEHRD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// DORMHR with ILO = 1, IHI = N: overwrite `c` by `op(Q) c` (`Side::Left`)
/// or `c op(Q)` (`Side::Right`), where `Q = H(0) ... H(n-2)` is stored in
/// `a` and `tau` as returned by [`super::dgehrd::dgehrd`].
pub fn dormhr(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let n = a.nrows();
    let nq = if side == Side::Left { c.nrows() } else { c.ncols() };
    assert_eq!(nq, n);
    let k = n.saturating_sub(1);
    let forward = (side == Side::Left) == (trans == Trans::Yes);
    for t in 0..k {
        let i = if forward { t } else { k - 1 - t };
        let mut v = Col::<f64>::zeros(n - i - 1);
        v[0] = 1.0;
        for r in 1..n - i - 1 {
            v[r] = a[(i + 1 + r, i)];
        }
        let sub = match side {
            Side::Left => c.as_mut().subrows_mut(i + 1, n - i - 1),
            _ => c.as_mut().subcols_mut(i + 1, n - i - 1),
        };
        dlarf(side, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgehrd::dgehrd;
    use faer::{mat, Mat};

    #[test]
    fn q_is_orthogonal_and_reduces() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut a = a0.clone();
        let t = dgehrd(0, 3, a.as_mut());
        let tau = [t[0], t[1]];
        let mut q = Mat::<f64>::identity(3, 3);
        dormhr(Side::Right, Trans::No, a.as_ref(), &tau, q.as_mut());
        let mut qt = Mat::<f64>::identity(3, 3);
        dormhr(Side::Left, Trans::Yes, a.as_ref(), &tau, qt.as_mut());
        let mut q2 = Mat::<f64>::identity(3, 3);
        dormhr(Side::Left, Trans::No, a.as_ref(), &tau, q2.as_mut());
        let mut qt2 = Mat::<f64>::identity(3, 3);
        dormhr(Side::Right, Trans::Yes, a.as_ref(), &tau, qt2.as_mut());
        let h = &qt * &a0 * &q;
        for i in 0..3 {
            for j in 0..3 {
                assert!((qt[(i, j)] - q[(j, i)]).abs() < 1e-14);
                assert!((q2[(i, j)] - q[(i, j)]).abs() < 1e-14);
                assert!((qt2[(i, j)] - qt[(i, j)]).abs() < 1e-14);
                if i <= j + 1 {
                    assert!((h[(i, j)] - a[(i, j)]).abs() < 1e-12);
                }
            }
        }
        assert!(h[(2, 0)].abs() < 1e-12);
    }
}
