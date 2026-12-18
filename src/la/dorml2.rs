//! DORML2: apply Q from DGELQ2 (also stands for DORMLQ).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::{Side, Trans};
use faer::{MatMut, MatRef};

/// DORML2: `c = op(Q) * c` (`Side::Left`) or `c = c * op(Q)` (`Side::Right`),
/// `Q = H(k)...H(1)` with reflector `i` right of the diagonal of row `i` of `a`
/// (`k = a.nrows()`, `a.ncols()` = order of Q). The lower triangle of `a` is not referenced.
pub fn dorml2(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let left = side == Side::Left;
    let nq = if left { c.nrows() } else { c.ncols() };
    let k = a.nrows();
    assert_eq!(a.ncols(), nq);
    assert!(k <= nq && tau.len() >= k);
    let forward = left == (trans == Trans::No);
    for s in 0..k {
        let i = if forward { s } else { k - 1 - s };
        let mut v = a.row(i).subcols(i, nq - i).transpose().to_owned();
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
    use crate::la::dgelq2::dgelq2;
    use faer::{mat, Mat};

    #[test]
    fn a_qt_is_l() {
        let a0 = mat![[1.0, 3.0, 5.0], [2.0, 4.0, 7.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 2];
        dgelq2(a.as_mut(), &mut tau);
        let mut c = a0.clone();
        dorml2(Side::Right, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        for j in 0..3 {
            for i in 0..2 {
                let e = if i >= j { a[(i, j)] } else { 0.0 };
                assert!((c[(i, j)] - e).abs() < 1e-12);
            }
        }
        dorml2(Side::Right, Trans::No, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &a0).norm_max() < 1e-12);
        let c0 = Mat::from_fn(3, 2, |i, j| (i + 2 * j) as f64);
        let mut c = c0.clone();
        dorml2(Side::Left, Trans::No, a.as_ref(), &tau, c.as_mut());
        dorml2(Side::Left, Trans::Yes, a.as_ref(), &tau, c.as_mut());
        assert!((&c - &c0).norm_max() < 1e-12);
    }
}
