//! DORMQR (SIDE = 'L'): apply Q or Q' from a DGEQRF/DGEQP3 factorization.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Trans;
use faer::{MatMut, MatRef};

/// DORMQR with SIDE = 'L': `c = op(Q) * c`, `Q = H(0) ... H(k-1)` with the
/// Householder vectors below the diagonal of the first `k = tau.len()`
/// columns of `a` (unit leading entry implied).
pub fn dormqr_left(trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let m = c.nrows();
    assert!(a.nrows() == m && tau.len() <= a.ncols());
    let k = tau.len();
    let apply = |i: usize, c: &mut MatMut<'_, f64>| {
        if tau[i] == 0.0 {
            return;
        }
        for j in 0..c.ncols() {
            let mut s = c[(i, j)];
            for r in i + 1..m {
                s += a[(r, i)] * c[(r, j)];
            }
            s *= tau[i];
            c[(i, j)] -= s;
            for r in i + 1..m {
                c[(r, j)] -= s * a[(r, i)];
            }
        }
    };
    if trans == Trans::Yes {
        for i in 0..k {
            apply(i, &mut c);
        }
    } else {
        for i in (0..k).rev() {
            apply(i, &mut c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgeqp3::dgeqp3;
    use faer::mat;

    #[test]
    fn qt_then_q_is_identity_and_qt_a_is_r() {
        let a0 = mat![[1.0, 5.0], [2.0, 1.0], [0.0, 3.0]];
        let mut a = a0.clone();
        let (p, tau) = dgeqp3(a.as_mut());
        let mut c = faer::Mat::from_fn(3, 2, |i, j| a0[(i, p[j])]);
        dormqr_left(Trans::Yes, a.as_ref(), &tau, c.as_mut());
        for j in 0..2 {
            for i in 0..3 {
                let r = if i <= j { a[(i, j)] } else { 0.0 };
                assert!((c[(i, j)] - r).abs() < 1e-13);
            }
        }
        dormqr_left(Trans::No, a.as_ref(), &tau, c.as_mut());
        for j in 0..2 {
            for i in 0..3 {
                assert!((c[(i, j)] - a0[(i, p[j])]).abs() < 1e-13);
            }
        }
    }
}
