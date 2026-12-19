//! MB02QD: minimum norm or given-free-part solution of a rank-deficient
//! linear least squares problem via complete orthogonal factorization (SSS-MB02QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlatzm::dlatzm;
use crate::la::dorm2r::dorm2r;
use crate::la::dtrsm::dtrsm;
use crate::la::dtzrzf::dtzrzf;
use crate::m::mb03::{mb03od, mb03oy, JobQr};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// Which solution MB02QD returns when A is rank deficient (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mb02qdJob {
    /// 'L': the minimum norm least squares solution.
    LeastSquares,
    /// 'F': the solution whose free part (in the RZ coordinates) is `y`.
    FreeGiven,
}

/// Result of MB02QD.
#[derive(Debug, Clone, PartialEq)]
pub struct Mb02qdResult {
    /// Effective rank of A.
    pub rank: usize,
    /// Estimates of the largest and smallest singular values of R11 and the
    /// smallest singular value of R(1:rank+1, 1:rank+1).
    pub sval: [f64; 3],
    /// Zero-based column permutation: column i of A P is column `jpvt[i]` of A.
    pub jpvt: Vec<usize>,
}

/// Purpose: MB02QD: solve `A X = B` in the least squares sense for an
/// m-by-n A of unknown rank, using QR with column pivoting, incremental
/// rank estimation and an RZ reduction of `[R11 R12]`.
/// Rationale: Faithful port; the output form of `a` (R11 and Z) and the
/// free-part semantics depend on the exact factorization.
/// Assumptions: `b` has `max(m, n)` rows and nrhs columns; on entry its first
/// m rows hold B, on exit its first n rows hold X. `initial` (length n) is
/// used only when `Some` (Fortran INIPER = 'P'): `initial[j]` marks column j
/// as an initial column. `y` is used only for `Mb02qdJob::FreeGiven` and
/// must then have at least `n - rank` rows and nrhs columns.
/// On exit `a` holds R11 in its leading rank-by-rank upper triangle and the
/// orthogonal factors as in the Fortran.
/// Reference: Req: SSS-MB02QD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02qd(
    job: Mb02qdJob,
    initial: Option<&[bool]>,
    rcond: f64,
    svlmax: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    y: Option<MatRef<'_, f64>>,
) -> Result<Mb02qdResult> {
    let (m, n) = (a.nrows(), a.ncols());
    let nrhs = b.ncols();
    let mn = m.min(n);
    if !(0.0..=1.0).contains(&rcond) {
        return Err(Error::IllegalArgument("RCOND"));
    }
    if svlmax < 0.0 {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    if nrhs > 0 && b.nrows() < m.max(n) {
        return Err(Error::IllegalArgument("B"));
    }
    if let Some(ini) = initial {
        if ini.len() != n {
            return Err(Error::IllegalArgument("JPVT"));
        }
    }
    let ident = |r: usize| Mb02qdResult { rank: r, sval: [0.0; 3], jpvt: (0..n).collect() };
    if mn == 0 {
        return Ok(ident(0));
    }
    let smlnum = dlamch(Mach::SafeMin) / dlamch(Mach::Precision);
    let bignum = 1.0 / smlnum;
    let scale = |mut x: MatMut<'_, f64>, from: f64, to: f64| {
        let f = to / from;
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                x[(i, j)] *= f;
            }
        }
    };
    let anrm = dlange(Norm::Max, a.as_ref());
    let mut iascl = 0;
    if anrm > 0.0 && anrm < smlnum {
        scale(a.as_mut(), anrm, smlnum);
        iascl = 1;
    } else if anrm > bignum {
        scale(a.as_mut(), anrm, bignum);
        iascl = 2;
    } else if anrm == 0.0 {
        if nrhs > 0 {
            b.as_mut().subrows_mut(0, m.max(n)).fill(0.0);
        }
        return Ok(ident(0));
    }
    let mut bnrm = 0.0;
    let mut ibscl = 0;
    if nrhs > 0 {
        bnrm = dlange(Norm::Max, b.as_ref().subrows(0, m));
        if bnrm > 0.0 && bnrm < smlnum {
            scale(b.as_mut().subrows_mut(0, m), bnrm, smlnum);
            ibscl = 1;
        } else if bnrm > bignum {
            scale(b.as_mut().subrows_mut(0, m), bnrm, bignum);
            ibscl = 2;
        }
    }
    let qr = match initial {
        Some(ini) => mb03od(JobQr::Factor, a.as_mut(), ini, rcond, svlmax)?,
        None => mb03oy(a.as_mut(), rcond, svlmax)?,
    };
    let rank = qr.rank;
    let ztau = if rank < n { dtzrzf(a.as_mut().subrows_mut(0, rank)) } else { Vec::new() };
    if nrhs > 0 {
        dorm2r(Side::Left, Trans::Yes, a.as_ref().subcols(0, mn), &qr.tau, b.as_mut().subrows_mut(0, m));
        dtrsm(
            Side::Left,
            Uplo::Upper,
            Trans::No,
            Diag::NonUnit,
            1.0,
            a.as_ref().submatrix(0, 0, rank, rank),
            b.as_mut().subrows_mut(0, rank),
        );
        if rank < n {
            let nr = n - rank;
            match job {
                Mb02qdJob::LeastSquares => b.as_mut().submatrix_mut(rank, 0, nr, nrhs).fill(0.0),
                Mb02qdJob::FreeGiven => {
                    let y = y.ok_or(Error::IllegalArgument("Y"))?;
                    if y.nrows() < nr || y.ncols() < nrhs {
                        return Err(Error::IllegalArgument("Y"));
                    }
                    b.as_mut().submatrix_mut(rank, 0, nr, nrhs).copy_from(y.submatrix(0, 0, nr, nrhs));
                }
            }
            for i in 0..rank {
                let v = a.as_ref().row(i).subcols(rank, nr).transpose().to_owned();
                let (top, bot) = b.as_mut().split_at_row_mut(rank);
                dlatzm(
                    Side::Left,
                    v.as_ref(),
                    ztau[i],
                    top.subrows_mut(i, 1),
                    bot.subrows_mut(0, nr),
                );
            }
        }
        // Undo the column permutation: x[jpvt[i]] = z[i].
        let mut tmp = vec![0.0; n];
        for j in 0..nrhs {
            for i in 0..n {
                tmp[qr.jpvt[i]] = b[(i, j)];
            }
            for i in 0..n {
                b[(i, j)] = tmp[i];
            }
        }
        if ibscl == 1 {
            scale(b.as_mut().subrows_mut(0, n), smlnum, bnrm);
        } else if ibscl == 2 {
            scale(b.as_mut().subrows_mut(0, n), bignum, bnrm);
        }
    }
    let unscale_r = |mut a: MatMut<'_, f64>, from: f64, to: f64| {
        for j in 0..rank {
            for i in 0..=j {
                a[(i, j)] *= to / from;
            }
        }
    };
    if iascl == 1 {
        if nrhs > 0 {
            scale(b.as_mut().subrows_mut(0, n), anrm, smlnum);
        }
        unscale_r(a.as_mut(), smlnum, anrm);
    } else if iascl == 2 {
        if nrhs > 0 {
            scale(b.as_mut().subrows_mut(0, n), anrm, bignum);
        }
        unscale_r(a.as_mut(), bignum, anrm);
    }
    Ok(Mb02qdResult { rank, sval: qr.sval, jpvt: qr.jpvt })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn full_rank_square() {
        let mut a = mat![[2.0, 1.0], [1.0, 3.0]];
        let mut b = mat![[3.0], [5.0]];
        let r = mb02qd(Mb02qdJob::LeastSquares, None, 1e-12, 0.0, a.as_mut(), b.as_mut(), None).unwrap();
        assert_eq!(r.rank, 2);
        assert!((b[(0, 0)] - 0.8).abs() < 1e-12 && (b[(1, 0)] - 1.4).abs() < 1e-12);
    }

    #[test]
    fn zero_matrix() {
        let mut a = Mat::<f64>::zeros(2, 3);
        let mut b = Mat::from_fn(3, 1, |_, _| 1.0);
        let r = mb02qd(Mb02qdJob::LeastSquares, None, 0.1, 0.0, a.as_mut(), b.as_mut(), None).unwrap();
        assert_eq!(r.rank, 0);
        assert!(b.col(0).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn bad_rcond() {
        let mut a = Mat::<f64>::zeros(1, 1);
        let mut b = Mat::<f64>::zeros(1, 1);
        assert!(mb02qd(Mb02qdJob::LeastSquares, None, 2.0, 0.0, a.as_mut(), b.as_mut(), None).is_err());
    }
}
