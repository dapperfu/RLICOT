//! LAPACK DGELSS: minimum norm least squares solution by SVD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::Result;
use crate::la::dgesvd::dgesvd;
use faer::{Mat, MatRef};

/// Result of [`dgelss`].
#[derive(Debug, Clone)]
pub struct DgelssOut {
    /// Minimum norm solution `X` (`n`-by-`nrhs`).
    pub x: Mat<f64>,
    /// Singular values of `A`, decreasing.
    pub s: Vec<f64>,
    /// Effective rank: singular values `> rcond * s[0]` (`rcond < 0` selects machine precision).
    pub rank: usize,
}

/// DGELSS: `min ||b - a x||` with minimum `||x||`, singular values below
/// `rcond * s_max` treated as zero.
///
/// Purpose: Rank-revealing least squares solver used by IB01QD and IB01RD.
/// Rationale: Computed from the thin SVD (faer) instead of LAPACK's bidiagonal QR iteration; the solution agrees within rounding.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgelss(a: MatRef<'_, f64>, b: MatRef<'_, f64>, rcond: f64) -> Result<DgelssOut> {
    let n = a.ncols();
    let nrhs = b.ncols();
    let (s, u, v) = dgesvd(a)?;
    let k = s.nrows();
    let rc = if rcond < 0.0 { f64::EPSILON } else { rcond };
    let thr = if k > 0 { (rc * s[0]).max(f64::MIN_POSITIVE) } else { 0.0 };
    let rank = (0..k).filter(|&i| s[i] > thr).count();
    let mut x = Mat::<f64>::zeros(n, nrhs);
    for i in 0..rank {
        for c in 0..nrhs {
            let mut t = 0.0;
            for r in 0..a.nrows() {
                t += u[(r, i)] * b[(r, c)];
            }
            t /= s[i];
            for j in 0..n {
                x[(j, c)] += v[(j, i)] * t;
            }
        }
    }
    Ok(DgelssOut { x, s: (0..k).map(|i| s[i]).collect(), rank })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_deficient_minimum_norm() {
        let a = faer::mat![[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
        let b = faer::mat![[2.0], [2.0], [0.0]];
        let o = dgelss(a.as_ref(), b.as_ref(), 1e-10).unwrap();
        assert_eq!(o.rank, 1);
        assert!((o.x[(0, 0)] - 1.0).abs() < 1e-14 && (o.x[(1, 0)] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn full_rank_square() {
        let a = faer::mat![[2.0, 0.0], [1.0, 3.0]];
        let b = faer::mat![[4.0], [11.0]];
        let o = dgelss(a.as_ref(), b.as_ref(), -1.0).unwrap();
        assert_eq!(o.rank, 2);
        assert!((o.x[(0, 0)] - 2.0).abs() < 1e-14 && (o.x[(1, 0)] - 3.0).abs() < 1e-14);
    }
}
