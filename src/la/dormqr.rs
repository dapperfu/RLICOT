//! LAPACK DORMQR: multiply by the orthogonal Q of DGEQRF (unblocked DORM2R algorithm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// DORMQR: `c <- op(Q) c` (`Side::Left`) or `c <- c op(Q)` (`Side::Right`)
/// with `Q = H(1) ... H(k)`, `k = tau.len()`, reflectors stored below the
/// diagonal of the first `k` columns of `a` as returned by DGEQRF. `a` has
/// as many rows as the order of Q.
pub fn dormqr(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let k = tau.len();
    let left = side != Side::Right;
    let nq = if left { c.nrows() } else { c.ncols() };
    assert_eq!(a.nrows(), nq);
    let forward = left == (trans == Trans::Yes);
    for step in 0..k {
        let i = if forward { step } else { k - 1 - step };
        let v = Col::<f64>::from_fn(nq - i, |r| if r == 0 { 1.0 } else { a[(i + r, i)] });
        let sub = if left {
            let nc = c.ncols();
            c.as_mut().submatrix_mut(i, 0, nq - i, nc)
        } else {
            let mc = c.nrows();
            c.as_mut().submatrix_mut(0, i, mc, nq - i)
        };
        dlarf(side, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgeqrf::dgeqrf;
    use faer::{mat, Mat};

    #[test]
    fn q_is_orthogonal_and_gives_r() {
        let a0 = mat![[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]];
        let mut a = a0.clone();
        let tau = dgeqrf(a.as_mut());
        let mut q = Mat::<f64>::identity(3, 3);
        dormqr(Side::Right, Trans::No, a.as_ref(), &tau, q.as_mut());
        let mut r = a0.clone();
        dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, r.as_mut());
        assert!(r[(1, 0)].abs() + r[(2, 0)].abs() + r[(2, 1)].abs() < 1e-12);
        assert!((&q * &r - &a0).norm_max() < 1e-12);
        let mut qt = Mat::<f64>::identity(3, 3);
        dormqr(Side::Left, Trans::No, a.as_ref(), &tau, qt.as_mut());
        assert!((&qt - &q).norm_max() < 1e-12);
    }
}
