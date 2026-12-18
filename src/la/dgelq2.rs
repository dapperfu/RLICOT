//! DGELQ2: unblocked Householder LQ factorization (also stands for DGELQF,
//! whose result equals it to rounding). Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::MatMut;

/// DGELQ2: `a = L * Q`. On exit L is on and below the diagonal, the
/// reflector vectors right of it; `tau` (length `min(m, n)`) gets their scalars.
pub fn dgelq2(mut a: MatMut<'_, f64>, tau: &mut [f64]) {
    let (m, n) = a.shape();
    let k = m.min(n);
    assert!(tau.len() >= k);
    for i in 0..k {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(i + 1, n - i - 1).transpose_mut());
        a[(i, i)] = alpha;
        if i + 1 < m {
            let mut v = a.as_ref().row(i).subcols(i, n - i).transpose().to_owned();
            v[0] = 1.0;
            dlarf(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i + 1, i, m - i - 1, n - i));
        }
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
        dgelq2(a.as_mut(), &mut tau);
        let l = Mat::from_fn(2, 2, |i, j| if i >= j { a[(i, j)] } else { 0.0 });
        let g: Mat<f64> = &l * l.transpose() - &a0 * a0.transpose();
        assert!(g.norm_max() < 1e-12);
    }
}
