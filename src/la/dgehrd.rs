//! DGEHRD: reduce a general matrix to upper Hessenberg form (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dlarf::dlarf;
use super::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// DGEHRD: `Q^T * A * Q = H` for rows/columns `ilo..ihi` (0-based, half-open
/// at `ihi`; the full reduction is `ilo = 0`, `ihi = n`). On return `a` holds
/// `H` on and above the first subdiagonal and the reflector vectors below it,
/// in LAPACK form; the returned `tau` has length `n - 1` (zero outside
/// `ilo..ihi-1`). This is the unblocked DGEHD2 algorithm, which gives the
/// blocked routine's result up to rounding.
/// Purpose: Hessenberg reduction with reflectors stored as LAPACK stores them.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgehrd(ilo: usize, ihi: usize, mut a: MatMut<'_, f64>) -> Col<f64> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert!(ilo <= ihi && ihi <= n);
    let mut tau = Col::<f64>::zeros(n.saturating_sub(1));
    for i in ilo..ihi.saturating_sub(1) {
        let mut alpha = a[(i + 1, i)];
        let t = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 2, ihi - i - 2));
        let mut v = Col::<f64>::zeros(ihi - i - 1);
        v[0] = 1.0;
        for k in 1..v.nrows() {
            v[k] = a[(i + 1 + k, i)];
        }
        dlarf(Side::Right, v.as_ref(), t, a.as_mut().submatrix_mut(0, i + 1, ihi, ihi - i - 1));
        dlarf(Side::Left, v.as_ref(), t, a.as_mut().submatrix_mut(i + 1, i + 1, ihi - i - 1, n - i - 1));
        a[(i + 1, i)] = alpha;
        tau[i] = t;
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn similarity() {
        let a0 = mat![[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 9.0]];
        let mut h = a0.clone();
        let tau = dgehrd(0, 4, h.as_mut());
        // Q = H(1) H(2) H(3), formed by applying each reflector to I.
        let mut q = Mat::<f64>::identity(4, 4);
        for j in 0..3 {
            let mut v = Col::<f64>::zeros(3 - j);
            v[0] = 1.0;
            for k in 1..3 - j {
                v[k] = h[(j + 1 + k, j)];
            }
            dlarf(Side::Right, v.as_ref(), tau[j], q.as_mut().submatrix_mut(0, j + 1, 4, 3 - j));
        }
        for j in 0..4 {
            for i in j + 2..4 {
                h[(i, j)] = 0.0;
            }
        }
        let r = q.transpose() * &a0 * &q;
        assert!((&r - &h).norm_max() < 1e-12);
    }
}
