//! DTZRZF: RZ factorization of an upper trapezoidal matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarfg::dlarfg;
use crate::la::dlarz::dlarz;
use crate::types::Side;
use faer::{Col, MatMut};

/// Purpose: DTZRZF: reduce the m-by-n (m <= n) upper trapezoidal `a` to
/// `[R 0] Z`; R overwrites the leading m-by-m triangle and the reflectors
/// defining Z the columns m..n. Returns tau (length m).
/// Rationale: The unblocked DLATRZ order (rows m-1 down to 0) is used; the
/// blocked LAPACK code computes the same reflectors.
/// Assumptions: The strictly lower part of `a` is not referenced.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtzrzf(mut a: MatMut<'_, f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    assert!(m <= n);
    let mut tau = vec![0.0; m];
    if m == n {
        return tau;
    }
    let l = n - m;
    for i in (0..m).rev() {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(m, l).transpose_mut());
        a[(i, i)] = alpha;
        let v = Col::from_fn(l, |k| a[(i, m + k)]);
        dlarz(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(0, i, i, n - i));
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// Rebuild [R 0] Z from the factored form and compare with the input.
    #[test]
    fn reconstructs_input() {
        let a0 = mat![[2.0, 1.0, 3.0, -1.0], [0.0, 4.0, 1.0, 2.0]];
        let mut a = a0.clone();
        let tau = dtzrzf(a.as_mut());
        let mut r = Mat::<f64>::zeros(2, 4);
        for j in 0..2 {
            for i in 0..=j {
                r[(i, j)] = a[(i, j)];
            }
        }
        // Z = H(0) H(1); [R 0] Z = ((r H(0)) H(1)).
        for i in 0..2 {
            let v = Col::from_fn(2, |k| a[(i, 2 + k)]);
            let mut full = Mat::<f64>::zeros(2, 4);
            full.copy_from(&r);
            // apply H(i) acting on columns i and 2..4
            let mut sub = Mat::<f64>::zeros(2, 4 - i);
            sub.copy_from(full.as_ref().subcols(i, 4 - i));
            dlarz(Side::Right, v.as_ref(), tau[i], sub.as_mut());
            r.as_mut().subcols_mut(i, 4 - i).copy_from(&sub);
        }
        assert!((&r - &a0).norm_max() < 1e-14);
    }
}
