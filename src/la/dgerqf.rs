//! LAPACK DGERQF: RQ factorization in Householder form (unblocked DGERQ2 algorithm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// DGERQF: `a = R Q` for m x n `a`, `k = min(m, n)`. On return R is in
/// the upper trapezoid ending at entry (m-1, n-1); row `m-k+i` left of
/// column `n-k+i` holds reflector `i`. Returns `tau`, `Q = H(1) ... H(k)`.
pub fn dgerqf(mut a: MatMut<'_, f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut tau = vec![0.0; k];
    for i in (0..k).rev() {
        let (r, c) = (m - k + i, n - k + i);
        let mut alpha = a[(r, c)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().row_mut(r).subcols_mut(0, c).transpose_mut());
        a[(r, c)] = alpha;
        if r > 0 {
            let v = Col::<f64>::from_fn(c + 1, |j| if j == c { 1.0 } else { a[(r, j)] });
            dlarf(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(0, 0, r, c + 1));
        }
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn reconstructs() {
        for a0 in [mat![[1.0, 2.0, 3.0, 1.0], [4.0, 5.0, 6.0, -2.0], [7.0, 8.0, 10.0, 0.5]], mat![[1.0, 2.0], [4.0, 5.0], [7.0, 9.0]]] {
            let (m, n) = (a0.nrows(), a0.ncols());
            let k = m.min(n);
            let mut a = a0.clone();
            let tau = dgerqf(a.as_mut());
            // R: entries on or above the diagonal ending at (m-1, n-1).
            let mut rq = Mat::<f64>::from_fn(m, n, |i, j| if j + m >= i + n { a[(i, j)] } else { 0.0 });
            for i in 0..k {
                let (r, c) = (m - k + i, n - k + i);
                let v = Col::<f64>::from_fn(c + 1, |j| if j == c { 1.0 } else { a[(r, j)] });
                dlarf(Side::Right, v.as_ref(), tau[i], rq.as_mut().subcols_mut(0, c + 1));
            }
            assert!((&rq - &a0).norm_max() < 1e-12);
        }
    }
}
