//! DGERQ2: unblocked Householder RQ factorization.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::MatMut;

/// DGERQ2: `a = R * Q`, `k = min(m, n)`. On exit R is in the last k columns
/// (m <= n) or on and above the (m-n)-th subdiagonal (m >= n); reflector `i`
/// is in row `m-k+i` left of column `n-k+i`, and `tau[i]` is its scalar.
pub fn dgerq2(mut a: MatMut<'_, f64>, tau: &mut [f64]) {
    let (m, n) = a.shape();
    let k = m.min(n);
    assert!(tau.len() >= k);
    for i in (0..k).rev() {
        let (r, c) = (m - k + i, n - k + i);
        let mut alpha = a[(r, c)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().row_mut(r).subcols_mut(0, c).transpose_mut());
        a[(r, c)] = alpha;
        let mut v = a.as_ref().row(r).subcols(0, c + 1).transpose().to_owned();
        v[c] = 1.0;
        dlarf(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(0, 0, r, c + 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn gram_preserved() {
        let a0 = mat![[1.0, 3.0, 5.0], [2.0, 4.0, 7.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 2];
        dgerq2(a.as_mut(), &mut tau);
        let r = Mat::from_fn(2, 2, |i, j| if i <= j { a[(i, j + 1)] } else { 0.0 });
        let g: Mat<f64> = &r * r.transpose() - &a0 * a0.transpose();
        assert!(g.norm_max() < 1e-12);
    }
}
