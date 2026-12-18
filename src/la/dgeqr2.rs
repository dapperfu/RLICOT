//! DGEQR2: unblocked Householder QR factorization (also stands for DGEQRF,
//! whose result equals it to rounding). Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::MatMut;

/// DGEQR2: `a = Q * R`. On exit R is on and above the diagonal, the
/// reflector vectors below it; `tau` (length `min(m, n)`) gets their scalars.
pub fn dgeqr2(mut a: MatMut<'_, f64>, tau: &mut [f64]) {
    let (m, n) = a.shape();
    let k = m.min(n);
    assert!(tau.len() >= k);
    for i in 0..k {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, m - i - 1));
        a[(i, i)] = alpha;
        if i + 1 < n {
            let mut v = a.as_ref().col(i).subrows(i, m - i).to_owned();
            v[0] = 1.0;
            dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, m - i, n - i - 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn gram_preserved() {
        let a0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let mut a = a0.clone();
        let mut tau = [0.0; 2];
        dgeqr2(a.as_mut(), &mut tau);
        let r = Mat::from_fn(2, 2, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let g: Mat<f64> = r.transpose() * &r - a0.transpose() * &a0;
        assert!(g.norm_max() < 1e-12);
    }
}
