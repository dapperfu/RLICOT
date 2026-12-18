//! DGESVD (JOBU = JOBVT = 'S'): thin singular value decomposition by faer.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Col, Mat, MatRef};

/// DGESVD with thin factors: `a = u * diag(s) * v^T`, singular values in
/// nonincreasing order. Returns `(s, u, v)` (note `v`, not `v^T`).
/// Fails with INFO = 1 when the iteration does not converge.
pub fn dgesvd(a: MatRef<'_, f64>) -> Result<(Col<f64>, Mat<f64>, Mat<f64>)> {
    let k = a.nrows().min(a.ncols());
    if k == 0 {
        return Ok((Col::zeros(0), Mat::zeros(a.nrows(), 0), Mat::zeros(a.ncols(), 0)));
    }
    let svd = a
        .thin_svd()
        .map_err(|_| Error::Computation { info: 1, reason: "SVD did not converge" })?;
    let s = Col::from_fn(k, |i| svd.S()[i]);
    Ok((s, svd.U().to_owned(), svd.V().to_owned()))
}

/// Result of [`dgesvd_full`]: `A = U * diag(s) * VT`, `s` in decreasing order.
pub struct Svd {
    pub s: Vec<f64>,
    pub u: Mat<f64>,
    pub vt: Mat<f64>,
}

/// DGESVD (JOBU = JOBVT = 'A') with full `U` (`m x m`) and `VT` (`n x n`). Singular vectors are
/// unique only up to sign (and rotation within repeated singular values), so
/// they may differ from LAPACK's by such factors. Returns `None` when the SVD
/// does not converge (LAPACK INFO > 0).
pub fn dgesvd_full(a: MatRef<'_, f64>) -> Option<Svd> {
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 {
        return Some(Svd { s: vec![], u: Mat::identity(m, m), vt: Mat::identity(n, n) });
    }
    let svd = a.svd().ok()?;
    let k = m.min(n);
    let s0: Vec<f64> = (0..k).map(|i| svd.S().column_vector()[i]).collect();
    let mut ord: Vec<usize> = (0..k).collect();
    ord.sort_by(|&i, &j| s0[j].total_cmp(&s0[i]));
    let (u0, v0) = (svd.U(), svd.V());
    let col = |c: usize| if c < k { ord[c] } else { c };
    let u = Mat::from_fn(m, m, |i, c| u0[(i, col(c))]);
    let vt = Mat::from_fn(n, n, |r, j| v0[(j, col(r))]);
    Some(Svd { s: ord.iter().map(|&i| s0[i]).collect(), u, vt })
}

/// DGESVD with JOBU = JOBVT = 'N': singular values only, decreasing.
pub fn dgesvd_values(a: MatRef<'_, f64>) -> Option<Vec<f64>> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Some(vec![]);
    }
    let mut s = a.singular_values().ok()?;
    s.sort_by(|x, y| y.total_cmp(x));
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::matmul::matmul;
    use faer::{mat, Accum, Par};

    #[test]
    fn reconstructs() {
        let a = mat![[3.0, 1.0], [1.0, 3.0], [0.0, 2.0]];
        let (s, u, v) = dgesvd(a.as_ref()).unwrap();
        assert!(s[0] >= s[1]);
        let us = Mat::from_fn(3, 2, |i, j| u[(i, j)] * s[j]);
        let mut r = Mat::<f64>::zeros(3, 2);
        matmul(r.as_mut(), Accum::Replace, us.as_ref(), v.transpose(), 1.0, Par::Seq);
        for i in 0..3 {
            for j in 0..2 {
                assert!((r[(i, j)] - a[(i, j)]).abs() < 1e-13);
            }
        }
    }
}
