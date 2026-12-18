//! MB03OD: rank-revealing QR with column pivoting and incremental condition estimation (SSS-MB03OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqpf::dgeqpf;
use crate::la::dlaic1::{dlaic1, IcJob};
use faer::{Col, MatMut, MatRef};

/// Whether MB03OD factors `A` first (Fortran JOBQR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobQr {
    /// 'Q': compute the QR factorization with column pivoting.
    Factor,
    /// 'N': `a` already holds the pivoted triangular factor R.
    Given,
}

/// Results of MB03OD / MB03OY.
#[derive(Debug, Clone, PartialEq)]
pub struct RankQr {
    /// Effective rank (order of R11).
    pub rank: usize,
    /// Estimates: largest and smallest singular values of R11, and the
    /// smallest singular value of R(1:rank+1, 1:rank+1).
    pub sval: [f64; 3],
    /// Zero-based column permutation (`jpvt[i] = k`: column i of A P is
    /// column k of A). Empty for `JobQr::Given`.
    pub jpvt: Vec<usize>,
    /// Householder scalar factors. Empty for `JobQr::Given`.
    pub tau: Vec<f64>,
}

/// Incremental condition estimation over the leading columns of upper
/// triangular `r`, shared by MB03OD (from rank 1). Returns rank and SVAL.
fn estimate(r: MatRef<'_, f64>, rcond: f64, svlmax: f64) -> (usize, [f64; 3]) {
    let mn = r.nrows().min(r.ncols());
    let mut xmin = Col::<f64>::zeros(mn);
    let mut xmax = Col::<f64>::zeros(mn);
    xmin[0] = 1.0;
    xmax[0] = 1.0;
    let mut smax = r[(0, 0)].abs();
    let mut smin = smax;
    if smax == 0.0 || svlmax * rcond > smax {
        return (0, [smax, 0.0, 0.0]);
    }
    let mut rank = 1;
    let mut sminpr = smin;
    while rank < mn {
        let i = rank;
        let w = r.col(i).subrows(0, rank);
        let gamma = r[(i, i)];
        let (smn, s1, c1) = dlaic1(IcJob::Smallest, xmin.as_ref().subrows(0, rank), smin, w, gamma);
        let (smaxpr, s2, c2) = dlaic1(IcJob::Largest, xmax.as_ref().subrows(0, rank), smax, w, gamma);
        sminpr = smn;
        if svlmax * rcond <= smaxpr && svlmax * rcond <= sminpr && smaxpr * rcond <= sminpr {
            for k in 0..rank {
                xmin[k] *= s1;
                xmax[k] *= s2;
            }
            xmin[rank] = c1;
            xmax[rank] = c2;
            smin = sminpr;
            smax = smaxpr;
            rank += 1;
        } else {
            break;
        }
    }
    (rank, [smax, smin, sminpr])
}

/// MB03OD: `A P = Q R` with R11 the largest leading block whose estimated
/// condition number is below `1/rcond` (and, when `svlmax > 0`, whose
/// singular value estimates are not below `svlmax*rcond`).
/// With `JobQr::Factor`, `initial[j] == true` marks column j as an initial
/// column moved to the front before pivoting (all false is preferable for
/// rank determination); `a` receives R and the Householder vectors.
/// With `JobQr::Given`, `a` must hold R (its strict lower part and
/// `initial` are not referenced).
pub fn mb03od(job: JobQr, mut a: MatMut<'_, f64>, initial: &[bool], rcond: f64, svlmax: f64) -> Result<RankQr> {
    let (m, n) = (a.nrows(), a.ncols());
    if rcond < 0.0 {
        return Err(Error::IllegalArgument("RCOND"));
    }
    if svlmax < 0.0 {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    if job == JobQr::Factor && initial.len() != n {
        return Err(Error::IllegalArgument("JPVT"));
    }
    let mn = m.min(n);
    let (mut jpvt, mut tau) = (Vec::new(), Vec::new());
    if mn == 0 {
        if job == JobQr::Factor {
            jpvt = (0..n).collect();
        }
        return Ok(RankQr { rank: 0, sval: [0.0; 3], jpvt, tau });
    }
    if job == JobQr::Factor {
        (jpvt, tau) = dgeqpf(a.as_mut(), initial);
    }
    let (rank, sval) = estimate(a.as_ref(), rcond, svlmax);
    Ok(RankQr { rank, sval, jpvt, tau })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn rank_two() {
        // Third column is the sum of the first two.
        let mut a = mat![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0], [2.0, 0.0, 2.0]];
        let r = mb03od(JobQr::Factor, a.as_mut(), &[false; 3], 1e-10, 0.0).unwrap();
        assert_eq!(r.rank, 2);
        assert!(r.sval[2] < 1e-12);
        let mut rr = a.clone();
        let g = mb03od(JobQr::Given, rr.as_mut(), &[], 1e-10, 0.0).unwrap();
        assert_eq!((g.rank, g.sval), (r.rank, r.sval));
        assert!(mb03od(JobQr::Factor, a.as_mut(), &[false; 3], -1.0, 0.0).is_err());
        let mut z = mat![[0.0, 0.0]];
        assert_eq!(mb03od(JobQr::Factor, z.as_mut(), &[false; 2], 0.1, 0.0).unwrap().rank, 0);
    }
}
