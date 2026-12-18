//! LAPACK DORGQR: form Q from QR-style reflectors, ported from the
//! unblocked reference algorithm DORG2R.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dlarf::dlarf;
use crate::types::Side;
use faer::{Col, MatMut};

/// DORGQR: overwrite the `m x n` matrix `a` (`m >= n`) by the first `n`
/// columns of `Q = H(0) ... H(k-1)`, `k = tau.len() <= n`, where reflector
/// `i` has `v = [0; ..; 1; a[i+1.., i]]` (one at row `i`) on entry.
pub fn dorgqr(mut a: MatMut<'_, f64>, tau: &[f64]) {
    let (m, n, k) = (a.nrows(), a.ncols(), tau.len());
    assert!(m >= n && n >= k);
    for j in k..n {
        for l in 0..m {
            a[(l, j)] = 0.0;
        }
        a[(j, j)] = 1.0;
    }
    for i in (0..k).rev() {
        if i + 1 < n {
            let mut v = Col::<f64>::zeros(m - i);
            v[0] = 1.0;
            for r in 1..m - i {
                v[r] = a[(i + r, i)];
            }
            dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, m - i, n - i - 1));
        }
        for l in i + 1..m {
            a[(l, i)] *= -tau[i];
        }
        a[(i, i)] = 1.0 - tau[i];
        for l in 0..i {
            a[(l, i)] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dlarfg::dlarfg;
    use faer::{mat, Mat};

    #[test]
    fn orthogonal_q_from_qr_reflectors() {
        // Unblocked QR (DGEQR2) of a, then Q^T a must be upper triangular.
        let a0 = mat![[2.0, -1.0, 0.5], [1.0, 3.0, 1.0], [0.0, 1.0, -2.0], [4.0, 0.0, 1.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 3];
        for i in 0..3 {
            let mut alpha = a[(i, i)];
            tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, 3 - i));
            let mut v = Col::<f64>::zeros(4 - i);
            v[0] = 1.0;
            for r in 1..4 - i {
                v[r] = a[(i + r, i)];
            }
            dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, 4 - i, 2 - i));
            a[(i, i)] = alpha;
        }
        let r = a.clone();
        dorgqr(a.as_mut(), &tau);
        let qtq = a.transpose() * &a;
        let qta = a.transpose() * &a0;
        let eye = Mat::<f64>::identity(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert!((qtq[(i, j)] - eye[(i, j)]).abs() < 1e-14);
                let e = if i <= j { r[(i, j)] } else { 0.0 };
                assert!((qta[(i, j)] - e).abs() < 1e-12);
            }
        }
    }
}
