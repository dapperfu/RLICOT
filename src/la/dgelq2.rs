//! LAPACK DGELQ2: unblocked LQ factorization.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// DGELQ2: `a = L * Q` for an m-by-n `a`. On exit the lower trapezoid holds
/// `L`; row `i` right of the diagonal holds the vector of reflector `H(i)`,
/// whose scalar factor is stored in `tau[i]`, `Q = H(k-1)...H(0)`,
/// `k = min(m, n)`. `tau` must have length at least `k`.
pub fn dgelq2(mut a: MatMut<'_, f64>, tau: &mut [f64]) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    assert!(tau.len() >= k);
    for i in 0..k {
        let (top, bottom) = a.as_mut().split_at_row_mut(i + 1);
        let mut row = top.row_mut(i).subcols_mut(i, n - i).transpose_mut();
        let (mut alpha, x) = row.as_mut().split_at_row_mut(1);
        tau[i] = dlarfg(&mut alpha[0], x);
        if i + 1 < m {
            let v = Col::from_fn(n - i, |j| if j == 0 { 1.0 } else { row[j] });
            dlarf(Side::Right, v.as_ref(), tau[i], bottom.subcols_mut(i, n - i));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn reconstructs() {
        for (m, n) in [(3, 5), (4, 4), (5, 3)] {
            let a0 = Mat::from_fn(m, n, |i, j| ((i * 7 + j * 3) % 5) as f64 - 1.7 + (i == j) as u8 as f64);
            let mut a = a0.clone();
            let mut tau = vec![0.0; m.min(n)];
            dgelq2(a.as_mut(), &mut tau);
            // Build Q^T = H(0) H(1) ... and check a0 * Q^T = [L 0].
            let mut r = a0.clone();
            for i in 0..m.min(n) {
                let v = Col::from_fn(n - i, |j| if j == 0 { 1.0 } else { a[(i, i + j)] });
                dlarf(Side::Right, v.as_ref(), tau[i], r.as_mut().subcols_mut(i, n - i));
            }
            for i in 0..m {
                for j in 0..n {
                    let want = if j <= i { a[(i, j)] } else { 0.0 };
                    assert!((r[(i, j)] - want).abs() < 1e-12, "{m}x{n} ({i},{j})");
                }
            }
        }
    }
}
