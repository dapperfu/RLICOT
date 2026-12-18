//! DGESVD (JOBU = JOBVT = 'A' or 'N'): singular value decomposition via faer.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Mat, MatRef};

/// Result of [`dgesvd`]: `A = U * diag(s) * VT`, `s` in decreasing order.
pub struct Svd {
    pub s: Vec<f64>,
    pub u: Mat<f64>,
    pub vt: Mat<f64>,
}

/// DGESVD with full `U` (`m x m`) and `VT` (`n x n`). Singular vectors are
/// unique only up to sign (and rotation within repeated singular values), so
/// they may differ from LAPACK's by such factors. Returns `None` when the SVD
/// does not converge (LAPACK INFO > 0).
pub fn dgesvd(a: MatRef<'_, f64>) -> Option<Svd> {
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
    use faer::mat;

    #[test]
    fn decomposes() {
        let a = mat![[3.0, 0.0], [0.0, -5.0], [0.0, 0.0]];
        let r = dgesvd(a.as_ref()).unwrap();
        assert!((r.s[0] - 5.0).abs() < 1e-14 && (r.s[1] - 3.0).abs() < 1e-14);
        let mut sig = Mat::<f64>::zeros(3, 2);
        sig[(0, 0)] = r.s[0];
        sig[(1, 1)] = r.s[1];
        let b = &r.u * &sig * &r.vt;
        for i in 0..3 {
            for j in 0..2 {
                assert!((b[(i, j)] - a[(i, j)]).abs() < 1e-13);
            }
        }
        let v = dgesvd_values(a.transpose()).unwrap();
        assert!((v[0] - 5.0).abs() < 1e-14 && (v[1] - 3.0).abs() < 1e-14);
    }
}
