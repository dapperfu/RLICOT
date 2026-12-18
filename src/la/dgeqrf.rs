//! LAPACK DGEQRF: QR factorization by Householder reflectors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// DGEQRF: `a = Q R` with `Q = H(1)...H(k)`, `k = min(m, n)`. On return the
/// upper triangle of `a` holds `R` and column `i` below the diagonal holds
/// `v_i` (unit leading entry implied), in LAPACK storage. Returns `tau`.
pub fn dgeqrf(mut a: MatMut<'_, f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut tau = vec![0.0; k];
    for i in 0..k {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, m - i - 1));
        a[(i, i)] = alpha;
        if i + 1 < n {
            let v = Col::from_fn(m - i, |t| if t == 0 { 1.0 } else { a[(i + t, i)] });
            dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, m - i, n - i - 1));
        }
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dormqr::dormqr;
    use crate::types::Trans;
    use faer::{mat, Mat};

    #[test]
    fn reproduces_a() {
        let a0 = mat![[2.0, 1.0], [1.0, 3.0], [4.0, -1.0]];
        let mut a = a0.clone();
        let tau = dgeqrf(a.as_mut());
        let mut r = Mat::from_fn(3, 2, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        dormqr(Side::Left, Trans::No, a.as_ref(), &tau, r.as_mut());
        assert!((r - a0).norm_max() < 1e-14);
    }
}
