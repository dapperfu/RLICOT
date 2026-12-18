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
