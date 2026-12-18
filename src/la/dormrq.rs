//! DORMRQ: multiply by the orthogonal matrix Q of DGERQF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// Purpose: DORMRQ: `c = op(Q) c` (`Side::Left`) or `c = c op(Q)` (`Side::Right`)
/// with `Q = H(0) ... H(k-1)` from DGERQF stored in the k rows of `a`
/// (`a.ncols()` = order of Q) and `tau`.
/// Rationale: Unblocked DORMR2 order; the blocked LAPACK code gives the same product.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dormrq(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let k = a.nrows();
    let nq = if side == Side::Left { c.nrows() } else { c.ncols() };
    assert_eq!(a.ncols(), nq);
    let forward = (side == Side::Left) != (trans == Trans::No);
    let order: Vec<usize> = if forward { (0..k).collect() } else { (0..k).rev().collect() };
    for i in order {
        let ni = nq - k + i + 1;
        let v = Col::from_fn(ni, |j| if j == ni - 1 { 1.0 } else { a[(i, j)] });
        let sub = if side == Side::Left { c.as_mut().subrows_mut(0, ni) } else { c.as_mut().subcols_mut(0, ni) };
        dlarf(side, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgerqf::dgerqf;
    use faer::{mat, Mat};

    #[test]
    fn q_orthogonal_both_sides() {
        let mut a = mat![[2.0, 1.0, 3.0], [1.0, 4.0, 1.0]];
        let tau = dgerqf(a.as_mut());
        let mut q = Mat::<f64>::identity(3, 3);
        dormrq(Side::Left, Trans::No, a.as_ref(), &tau, q.as_mut());
        let mut qt = Mat::<f64>::identity(3, 3);
        dormrq(Side::Right, Trans::Yes, a.as_ref(), &tau, qt.as_mut());
        assert!((&q - qt.transpose()).norm_max() < 1e-14);
        let id: Mat<f64> = &q * q.transpose();
        assert!((&id - Mat::<f64>::identity(3, 3)).norm_max() < 1e-14);
    }
}
