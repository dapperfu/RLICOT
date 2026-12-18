//! MB02QY: minimum-norm least squares solution from the rank-revealing QR of MB03OD (SSS-MB02QY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlascl, dlaset, PRECISION, SAFE_MIN};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlantr::dlantr;
use crate::la::dormrz::dormrz;
use crate::la::dtrsm::dtrsm;
use crate::la::dtzrzf::dtzrzf;
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::MatMut;

/// Purpose: Overwrite the leading n rows of `b` (max(m,n)-by-nrhs, holding Q'B
/// in its first m rows) with the minimum-norm solution of min ||A X - B||,
/// given the leading min(m,n)-by-n triangle R of the m-by-n `a` from MB03OD
/// and its column permutation `jpvt` (0-based: column i of A P is column
/// `jpvt[i]` of A).
/// Rationale: When rank < n, A is overwritten by the RZ factors of DTZRZF and
/// their tau is returned; when rank = n, A is unchanged and tau is all zero.
/// Assumptions: The strictly lower part of `a` is not referenced.
/// Reference: Req: SSS-MB02QY, plans/20261218_173616_complete-slicot-port.md
pub fn mb02qy(rank: usize, mut a: MatMut<'_, f64>, jpvt: &[usize], mut b: MatMut<'_, f64>) -> Result<Vec<f64>> {
    let (m, n) = (a.nrows(), a.ncols());
    let mn = m.min(n);
    let nrhs = b.ncols();
    if rank > mn {
        return Err(Error::IllegalArgument("RANK"));
    }
    if jpvt.len() != n || jpvt.iter().any(|&p| p >= n) {
        return Err(Error::IllegalArgument("JPVT"));
    }
    if nrhs > 0 && b.nrows() != m.max(n) {
        return Err(Error::IllegalArgument("B"));
    }
    let mut tau = vec![0.0; mn];
    if mn.min(nrhs) == 0 {
        return Ok(tau);
    }
    let smlnum = SAFE_MIN / PRECISION;
    let bignum = 1.0 / smlnum;
    let (mut iascl, mut ibscl, mut anrm, mut bnrm) = (0, 0, 0.0, 0.0);
    if rank < n {
        anrm = dlantr(Norm::Max, Uplo::Upper, Diag::NonUnit, a.as_ref().subrows(0, rank));
        if anrm > 0.0 && anrm < smlnum {
            dlascl(Part::Upper, anrm, smlnum, a.as_mut().subrows_mut(0, rank))?;
            iascl = 1;
        } else if anrm > bignum {
            dlascl(Part::Upper, anrm, bignum, a.as_mut().subrows_mut(0, rank))?;
            iascl = 2;
        } else if anrm == 0.0 {
            dlaset(Part::Full, 0.0, 0.0, b.as_mut().subrows_mut(0, n));
            return Ok(tau);
        }
        bnrm = dlange(Norm::Max, b.as_ref().subrows(0, m));
        if bnrm > 0.0 && bnrm < smlnum {
            dlascl(Part::Full, bnrm, smlnum, b.as_mut().subrows_mut(0, m))?;
            ibscl = 1;
        } else if bnrm > bignum {
            dlascl(Part::Full, bnrm, bignum, b.as_mut().subrows_mut(0, m))?;
            ibscl = 2;
        }
        let t = dtzrzf(a.as_mut().subrows_mut(0, rank));
        tau[..rank].copy_from_slice(&t);
    }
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
        dlaset(Part::Full, 0.0, 0.0, b.as_mut().subrows_mut(rank, n - rank));
        dormrz(Side::Left, Trans::Yes, a.as_ref().subrows(0, rank), &tau[..rank], b.as_mut().subrows_mut(0, n));
        let mut bn = b.as_mut().subrows_mut(0, n);
        if iascl == 1 {
            dlascl(Part::Full, anrm, smlnum, bn.as_mut())?;
            dlascl(Part::Upper, smlnum, anrm, a.as_mut().submatrix_mut(0, 0, rank, rank))?;
        } else if iascl == 2 {
            dlascl(Part::Full, anrm, bignum, bn.as_mut())?;
            dlascl(Part::Upper, bignum, anrm, a.as_mut().submatrix_mut(0, 0, rank, rank))?;
        }
        if ibscl == 1 {
            dlascl(Part::Full, smlnum, bnrm, bn.as_mut())?;
        } else if ibscl == 2 {
            dlascl(Part::Full, bignum, bnrm, bn.as_mut())?;
        }
    }
    let mut w = vec![0.0; n];
    for j in 0..nrhs {
        for i in 0..n {
            w[jpvt[i]] = b[(i, j)];
        }
        for i in 0..n {
            b[(i, j)] = w[i];
        }
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn full_rank_and_rank_deficient() {
        // R of A P with P swapping columns 0 and 1.
        let mut r = mat![[2.0, 1.0], [0.0, 4.0]];
        let mut b = mat![[4.0], [8.0]];
        let tau = mb02qy(2, r.as_mut(), &[1, 0], b.as_mut()).unwrap();
        assert_eq!(tau, vec![0.0, 0.0]);
        assert!((&b - mat![[2.0], [1.0]]).norm_max() < 1e-15);
        // Rank 1: R = [3 4], minimum-norm solution of 3 x0 + 4 x1 = 5 is (0.6, 0.8).
        let mut r = mat![[3.0, 4.0], [0.0, 0.0]];
        let mut b = mat![[5.0], [0.0]];
        mb02qy(1, r.as_mut(), &[0, 1], b.as_mut()).unwrap();
        let d: Mat<f64> = &b - mat![[0.6], [0.8]];
        assert!(d.norm_max() < 1e-15);
    }
}
