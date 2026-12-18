//! LAPACK DGEHRD: Householder reduction to upper Hessenberg form, ported
//! from the unblocked reference algorithm DGEHD2 (same reflectors as DGEHRD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dlarf::dlarf;
use super::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// DGEHRD with ILO = 1, IHI = N: reduce square `a` to upper Hessenberg form
/// `Q^T a Q`. On return the Hessenberg matrix is in the upper part of `a`,
/// reflector `i` has `v = [0; ..; 0; 1; a[i+2.., i]]` (one at row `i+1`), and
/// its factor is `tau[i]`, `i = 0..n-1` (`tau.len() >= n - 1`).
pub fn dgehrd(mut a: MatMut<'_, f64>, tau: &mut [f64]) {
    let n = a.nrows();
    assert_eq!(n, a.ncols());
    assert!(tau.len() + 1 >= n);
    for i in 0..n.saturating_sub(1) {
        let mut alpha = a[(i + 1, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 2, n - i - 2));
        let mut v = Col::<f64>::zeros(n - i - 1);
        v[0] = 1.0;
        for r in 1..n - i - 1 {
            v[r] = a[(i + 1 + r, i)];
        }
        dlarf(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(0, i + 1, n, n - i - 1));
        dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i + 1, i + 1, n - i - 1, n - i - 1));
        a[(i + 1, i)] = alpha;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn hessenberg_and_similarity() {
        let a0 = mat![[4.0, 1.0, -2.0, 2.0], [1.0, 2.0, 0.0, 1.0], [-2.0, 0.0, 3.0, -2.0], [2.0, 1.0, -2.0, -1.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 3];
        dgehrd(a.as_mut(), &mut tau);
        // Rebuild Q = H0 H1 H2 and check Q^T a0 Q equals the Hessenberg part.
        let mut q = faer::Mat::<f64>::identity(4, 4);
        for i in 0..3 {
            let mut v = Col::<f64>::zeros(3 - i);
            v[0] = 1.0;
            for r in 1..3 - i {
                v[r] = a[(i + 1 + r, i)];
            }
            dlarf(Side::Right, v.as_ref(), tau[i], q.as_mut().submatrix_mut(0, i + 1, 4, 3 - i));
        }
        let h = q.transpose() * &a0 * &q;
        for i in 0..4 {
            for j in 0..4 {
                let e = if i > j + 1 { 0.0 } else { a[(i, j)] };
                assert!((h[(i, j)] - e).abs() < 1e-12, "({i},{j})");
            }
        }
    }
}
