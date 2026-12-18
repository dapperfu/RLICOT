//! LAPACK DORMQR: multiply by the orthogonal factor of DGEQRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// DORMQR: `c := op(Q) c` (`Side::Left`) or `c := c op(Q)` (otherwise), with
/// `Q = H(1)...H(k)` stored by [`dgeqrf`](crate::la::dgeqrf::dgeqrf) in the
/// columns of `a` below the diagonal and `k = tau.len()`.
pub fn dormqr(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let k = tau.len();
    let left = side == Side::Left;
    let nq = if left { c.nrows() } else { c.ncols() };
    assert!(a.nrows() == nq && a.ncols() >= k && k <= nq);
    let forward = left != (trans == Trans::No);
    for t in 0..k {
        let i = if forward { t } else { k - 1 - t };
        let v = Col::from_fn(nq - i, |r| if r == 0 { 1.0 } else { a[(i + r, i)] });
        if left {
            let rows = c.nrows() - i;
            dlarf(side, v.as_ref(), tau[i], c.as_mut().subrows_mut(i, rows));
        } else {
            let cols = c.ncols() - i;
            dlarf(side, v.as_ref(), tau[i], c.as_mut().subcols_mut(i, cols));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgeqrf::dgeqrf;
    use faer::{mat, Mat};

    #[test]
    fn orthogonal_and_consistent() {
        let mut a = mat![[2.0, 1.0], [1.0, 3.0], [4.0, -1.0]];
        let tau = dgeqrf(a.as_mut());
        let mut q = Mat::<f64>::identity(3, 3);
        dormqr(Side::Left, Trans::No, a.as_ref(), &tau, q.as_mut());
        let mut qtq = q.transpose().to_owned();
        dormqr(Side::Right, Trans::No, a.as_ref(), &tau, qtq.as_mut());
        let mut i = q.clone();
        dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, i.as_mut());
        assert!((i - Mat::<f64>::identity(3, 3)).norm_max() < 1e-14);
        assert!((qtq - Mat::<f64>::identity(3, 3)).norm_max() < 1e-14);
    }
}
