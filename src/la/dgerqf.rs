//! DGERQF: RQ factorization of a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// Purpose: DGERQF: `a = R Q` for m-by-n `a`, k = min(m, n). R is stored in
/// the upper trapezoid ending at the last column; reflector i (0-based, i < k)
/// is `H(i) = I - tau[i] v v'` with `v[n-k+i] = 1`, `v[n-k+i+1..] = 0` and
/// `v[..n-k+i]` stored in row `m-k+i`. `Q = H(0) ... H(k-1)`.
/// Rationale: The unblocked DGERQ2 order is used; the blocked code gives the same reflectors.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgerqf(mut a: MatMut<'_, f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut tau = vec![0.0; k];
    for i in (0..k).rev() {
        let (row, col) = (m - k + i, n - k + i);
        let mut alpha = a[(row, col)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().row_mut(row).subcols_mut(0, col).transpose_mut());
        a[(row, col)] = alpha;
        let v = Col::from_fn(col + 1, |j| if j == col { 1.0 } else { a[(row, j)] });
        dlarf(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(0, 0, row, col + 1));
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dormrq::dormrq;
    use crate::types::Trans;
    use faer::{mat, Mat};

    #[test]
    fn r_times_q_gives_a() {
        let a0 = mat![[2.0, 1.0, 3.0, -1.0], [1.0, 4.0, 1.0, 2.0]];
        let mut a = a0.clone();
        let tau = dgerqf(a.as_mut());
        let r = Mat::from_fn(2, 4, |i, j| if j >= i + 2 { a[(i, j)] } else { 0.0 });
        let mut rq = r.clone();
        dormrq(Side::Right, Trans::No, a.as_ref(), &tau, rq.as_mut());
        assert!((&rq - &a0).norm_max() < 1e-14);
    }
}
