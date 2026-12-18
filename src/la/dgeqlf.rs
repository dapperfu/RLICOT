//! DGEQLF: QL factorization by Householder reflectors (unblocked DGEQL2 order).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::MatMut;

/// DGEQLF: `a = Q L`. With `k = min(m, n)`, on return the lower trapezoid
/// ending at `a[(m-k.., n-k..)]` holds `L` and the columns above it hold the
/// reflector vectors `v(i)` (unit entry at row `m-k+i` implied). Returns
/// `tau` (length `k`), `Q = H(k) ... H(1)`.
pub fn dgeqlf(mut a: MatMut<'_, f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut tau = vec![0.0; k];
    for i in (0..k).rev() {
        let (r, c) = (m - k + i, n - k + i);
        let (top, bot) = a.as_mut().col_mut(c).split_at_row_mut(r);
        let mut alpha = bot[0];
        tau[i] = dlarfg(&mut alpha, top);
        let mut v = a.as_ref().col(c).subrows(0, r + 1).to_owned();
        v[r] = 1.0;
        dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(0, 0, r + 1, c));
        a[(r, c)] = alpha;
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Mat, mat};

    #[test]
    fn reconstruct() {
        let a0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let mut a = a0.clone();
        let tau = dgeqlf(a.as_mut());
        // Q = H(2) H(1); rebuild Q L.
        let mut l = Mat::<f64>::zeros(3, 2);
        for j in 0..2 {
            for i in 0..3 {
                if i >= j + 1 {
                    l[(i, j)] = a[(i, j)];
                }
            }
        }
        for i in 0..2 {
            let r = 1 + i;
            let mut v = Mat::<f64>::zeros(3, 1);
            for p in 0..r {
                v[(p, 0)] = a[(p, i)];
            }
            v[(r, 0)] = 1.0;
            dlarf(Side::Left, v.col(0), tau[i], l.as_mut());
        }
        assert!((&l - &a0).norm_max() < 1e-13);
    }
}
