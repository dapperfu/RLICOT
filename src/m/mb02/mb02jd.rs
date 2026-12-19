//! MB02JD: full QR factorization of a block Toeplitz matrix (SSS-MB02JD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dorgqr::dorgqr;
use crate::m::mb02::mb02id::block_toeplitz;
use faer::{Col, Mat, MatRef};

/// Outputs of MB02JD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JdJob {
    /// 'Q': compute Q and R.
    Q,
    /// 'R': compute R only.
    R,
}

/// MB02JD: for the `m*k`-by-`n*l` block Toeplitz matrix T given by its
/// first block column `tc` (`m*k`-by-`l`) and the remaining blocks `tr`
/// (`k`-by-`(n-1)*l`) of its first block row, computes `T = Q R^T` with
/// `Q` (`m*k`-by-`p`, `p = min(m*k, n*l)`, orthonormal columns; `None` for
/// `JdJob::R`) and `R` (`n*l`-by-`p`, lower trapezoidal). INFO = 1
/// (Computation) when the first `p` columns of T are numerically rank
/// deficient.
///
/// Purpose: QR factorization of a block Toeplitz matrix.
/// Rationale: Householder QR of the explicit T gives the same factors as
/// the Schur algorithm for full rank T, up to a sign per column of Q and R
/// (the MB02JD.res example differs only in the sign of its last column).
/// Constraints: All block columns are computed in one call (P = 0, S
/// maximal in the Fortran), so TC and TR are always required.
/// Reference: Req: SSS-MB02JD, plans/20261218_173616_complete-slicot-port.md
pub fn mb02jd(
    job: JdJob,
    k: usize,
    l: usize,
    m: usize,
    n: usize,
    tc: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
) -> Result<(Option<Mat<f64>>, Mat<f64>)> {
    let (mk, nl) = (m * k, n * l);
    if tc.nrows() != mk || tc.ncols() != l {
        return Err(Error::IllegalArgument("TC"));
    }
    if tr.nrows() != k || tr.ncols() != n.saturating_sub(1) * l {
        return Err(Error::IllegalArgument("TR"));
    }
    let p = mk.min(nl);
    let mut a = block_toeplitz(k, l, m, n, tc, tr);
    let tau = dgeqrf(a.as_mut());
    let rmax = (0..p).map(|i| a[(i, i)].abs()).fold(0.0, f64::max);
    if (0..p).any(|i| a[(i, i)].abs() <= rmax * f64::EPSILON * mk.max(nl) as f64) {
        return Err(Error::Computation { info: 1, reason: "the leading columns of T are numerically not of full rank" });
    }
    let r = Mat::from_fn(nl, p, |i, j| if i >= j { a[(j, i)] } else { 0.0 });
    let q = (job == JdJob::Q).then(|| {
        let mut q = a.as_ref().subcols(0, p).to_owned();
        dorgqr(q.as_mut(), Col::from_fn(p, |i| tau[i]).as_ref());
        q
    });
    Ok((q, r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reconstructs_t() {
        let tc = mat![[1.0, 2.0], [3.0, 1.0], [0.5, 4.0]];
        let tr = mat![[2.0, -1.0]];
        let t = block_toeplitz(1, 2, 3, 2, tc.as_ref(), tr.as_ref());
        let (q, r) = mb02jd(JdJob::Q, 1, 2, 3, 2, tc.as_ref(), tr.as_ref()).unwrap();
        let q = q.unwrap();
        assert!((&q * r.transpose() - &t).norm_max() < 1e-12);
        assert!((q.transpose() * &q - Mat::<f64>::identity(3, 3)).norm_max() < 1e-12);
        assert!(mb02jd(JdJob::R, 1, 2, 3, 2, tc.as_ref(), tr.as_ref()).unwrap().0.is_none());
    }

    #[test]
    fn rank_deficient() {
        let tc = mat![[0.0], [0.0]];
        let tr = Mat::<f64>::zeros(1, 0);
        assert!(matches!(mb02jd(JdJob::R, 1, 1, 2, 1, tc.as_ref(), tr.as_ref()), Err(Error::Computation { info: 1, .. })));
    }
}
