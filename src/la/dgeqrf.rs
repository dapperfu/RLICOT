//! LAPACK DGEQRF: QR factorization in Householder form (unblocked DGEQR2 algorithm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// DGEQRF: `a = Q R`. On return `R` is in the upper triangle and the
/// reflector vectors below the diagonal, as in LAPACK; returns `tau`
/// (length `min(m, n)`), `Q = H(1) ... H(k)`.
pub fn dgeqrf(mut a: MatMut<'_, f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut tau = vec![0.0; k];
    for i in 0..k {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, m - i - 1));
        a[(i, i)] = alpha;
        if i + 1 < n {
            let v = Col::<f64>::from_fn(m - i, |r| if r == 0 { 1.0 } else { a[(i + r, i)] });
            dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, m - i, n - i - 1));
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
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0], [1.0, -1.0, 2.0]];
        let mut a = a0.clone();
        let tau = dgeqrf(a.as_mut());
        let mut qr = Mat::<f64>::from_fn(4, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        for i in (0..3).rev() {
            let v = Col::<f64>::from_fn(4 - i, |r| if r == 0 { 1.0 } else { a[(i + r, i)] });
            dlarf(Side::Left, v.as_ref(), tau[i], qr.as_mut().subrows_mut(i, 4 - i));
        }
        assert!((&qr - &a0).norm_max() < 1e-12);
        assert!(a[(0, 0)] < 0.0);
    }
}
