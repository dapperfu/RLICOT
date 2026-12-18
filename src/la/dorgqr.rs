//! DORGQR: form the orthogonal matrix of a QR factorization (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dlarf::dlarf;
use crate::types::Side;
use faer::{Col, ColRef, MatMut};

/// DORGQR: overwrite the `m x n` matrix `a` (`m >= n`), whose first
/// `k = tau.nrows()` columns hold reflector vectors below the diagonal as
/// DGEQRF/DGEHRD store them, with the first `n` columns of
/// `Q = H(1) ... H(k)`. This is the unblocked DORG2R algorithm.
/// Purpose: Accumulate LAPACK-form reflectors into an explicit matrix.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dorgqr(mut a: MatMut<'_, f64>, tau: ColRef<'_, f64>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = tau.nrows();
    assert!(m >= n && n >= k);
    for j in k..n {
        a.as_mut().col_mut(j).fill(0.0);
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
        for r in i + 1..m {
            a[(r, i)] *= -tau[i];
        }
        a[(i, i)] = 1.0 - tau[i];
        for r in 0..i {
            a[(r, i)] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dlarfg::dlarfg;
    use faer::{col, Mat};

    #[test]
    fn single_reflector() {
        let mut alpha = 3.0;
        let mut x = col![4.0];
        let tau = dlarfg(&mut alpha, x.as_mut());
        let mut q = Mat::<f64>::zeros(2, 2);
        q[(1, 0)] = x[0];
        dorgqr(q.as_mut(), col![tau].as_ref());
        // Q is orthogonal and Q^T [3; 4] = [alpha; 0].
        let qtq = q.transpose() * &q;
        assert!((&qtq - Mat::<f64>::identity(2, 2)).norm_max() < 1e-14);
        assert!((q[(0, 0)] * 3.0 + q[(1, 0)] * 4.0 - alpha).abs() < 1e-14);
        assert!((q[(0, 1)] * 3.0 + q[(1, 1)] * 4.0).abs() < 1e-14);
    }
}
