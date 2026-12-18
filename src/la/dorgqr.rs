//! DORGQR: generate the M-by-N matrix Q with orthonormal columns defined by
//! the first K reflectors of a QR factorization (DORG2R algorithm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::types::Side;
use faer::MatMut;

/// DORGQR: on entry column `i < k` of `a` holds the reflector vector below the
/// diagonal (LAPACK layout); on exit `a` holds `Q = H(0) ... H(k-1)` restricted
/// to its first N columns. Requires `m >= n >= k`, `tau.len() >= k`.
pub fn dorgqr(k: usize, mut a: MatMut<'_, f64>, tau: &[f64]) {
    let (m, n) = (a.nrows(), a.ncols());
    assert!(m >= n && n >= k && tau.len() >= k);
    for j in k..n {
        for l in 0..m {
            a[(l, j)] = 0.0;
        }
        a[(j, j)] = 1.0;
    }
    for i in (0..k).rev() {
        if i + 1 < n {
            a[(i, i)] = 1.0;
            let (v, rest) = a.as_mut().submatrix_mut(i, i, m - i, n - i).split_at_col_mut(1);
            dlarf(Side::Left, v.as_ref().col(0), tau[i], rest);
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
    use faer::{mat, Mat};

    #[test]
    fn orthonormal_product() {
        // Two reflectors with v = (1, x, y)^T and tau = 2 / v^T v.
        let mut a = mat![[9.0, 9.0, 9.0], [0.5, 9.0, 9.0], [-1.0, 2.0, 9.0]];
        let tau = [2.0 / 2.25, 2.0 / 5.0];
        dorgqr(2, a.as_mut(), &tau);
        let h0 = Mat::<f64>::identity(3, 3) - mat![[1.0], [0.5], [-1.0]] * mat![[1.0, 0.5, -1.0]] * tau[0];
        let h1 = Mat::<f64>::identity(3, 3) - mat![[0.0], [1.0], [2.0]] * mat![[0.0, 1.0, 2.0]] * tau[1];
        let q: Mat<f64> = &h0 * &h1;
        for i in 0..3 {
            for j in 0..3 {
                assert!((a[(i, j)] - q[(i, j)]).abs() < 1e-14);
            }
        }
    }
}
