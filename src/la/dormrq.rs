//! LAPACK DORMRQ: multiply by the orthogonal Q of DGERQF (unblocked DORMR2 algorithm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// DORMRQ: `c <- op(Q) c` (`Side::Left`) or `c <- c op(Q)` (`Side::Right`)
/// with `Q = H(1) ... H(k)`, `k = tau.len()`. `a` is k x nq: the last k
/// rows of the matrix factored by DGERQF, row `i` holding reflector `i`
/// left of column `nq-k+i`.
pub fn dormrq(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let k = tau.len();
    let left = side != Side::Right;
    let nq = if left { c.nrows() } else { c.ncols() };
    assert_eq!(a.ncols(), nq);
    assert!(a.nrows() >= k);
    let forward = left == (trans == Trans::Yes);
    for step in 0..k {
        let i = if forward { step } else { k - 1 - step };
        let len = nq - k + i + 1;
        let v = Col::<f64>::from_fn(len, |j| if j == len - 1 { 1.0 } else { a[(i, j)] });
        let sub = if left {
            let nc = c.ncols();
            c.as_mut().submatrix_mut(0, 0, len, nc)
        } else {
            let mc = c.nrows();
            c.as_mut().submatrix_mut(0, 0, mc, len)
        };
        dlarf(side, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgerqf::dgerqf;
    use faer::{mat, Mat};

    #[test]
    fn q_is_orthogonal_and_gives_r() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]];
        let mut a = a0.clone();
        let tau = dgerqf(a.as_mut());
        let mut q = Mat::<f64>::identity(3, 3);
        dormrq(Side::Left, Trans::No, a.as_ref(), &tau, q.as_mut());
        let mut r = a0.clone();
        dormrq(Side::Right, Trans::Yes, a.as_ref(), &tau, r.as_mut());
        assert!(r[(0, 0)].abs() + r[(1, 0)].abs() + r[(1, 1)].abs() < 1e-12);
        assert!((&r * &q - &a0).norm_max() < 1e-12);
        let mut q2 = Mat::<f64>::identity(3, 3);
        dormrq(Side::Right, Trans::No, a.as_ref(), &tau, q2.as_mut());
        assert!((&q2 - &q).norm_max() < 1e-12);
        assert!((&q * q.transpose() - Mat::<f64>::identity(3, 3)).norm_max() < 1e-12);
    }
}
