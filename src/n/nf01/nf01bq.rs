//! NF01BQ: least squares solution of `J*x = b, D*x = 0` for the block
//! structured R of a Wiener system Jacobian (SSS-NF01BQ).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb02::{mb02yd, RankCond};
use crate::m::mb04::mb04ow;
use crate::n::nf01::nf01br::{nf01br, nf01br_nranks, Nf01brCond};
use crate::types::{Trans, Uplo};
use faer::{Col, Mat, MatMut};

/// Output of [`nf01bq`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nf01bq {
    /// Least squares solution x.
    pub x: Vec<f64>,
    /// Diagonal of the upper triangular S (Fortran DWORK(1:N)).
    pub sdiag: Vec<f64>,
    /// The solution z with x = P*z (Fortran DWORK(N+1:2N)).
    pub z: Vec<f64>,
    /// `(S(1:N-ST, N-ST+1:N))'`, ST-by-(N-ST) (Fortran DWORK(2N+1:)),
    /// when `bn > 1` and `bsn > 0`; empty otherwise.
    pub s: Mat<f64>,
}

/// NF01BQ: given `J*P = Q*R` with R block upper triangular (`bn` diagonal
/// blocks of order `bsn`, last block column of width `st`, compressed
/// N-by-(`bsn+st`) in `r` when `bn > 1` and `bsn > 0`, else full N-by-N),
/// the zero-based permutation `ipvt`, the diagonal `diag` of D and `qtb`,
/// the first N entries of `Q'*b`, solve `J*x = b, D*x = 0` in the least
/// squares sense through `P'*(J'*J + D*D)*P = S'*S`.
/// `ranks` (length [`nf01br_nranks`]) supplies the ranks of the S_k for
/// `cond = Use` and receives them otherwise; `tol <= 0` selects `N*EPS`.
/// On exit the strict lower triangles of the R_k in `r` hold the strict
/// upper triangles of the S_k (transposed); the rest of `r` is unchanged.
///
/// Purpose: Structure-exploiting QRSOLV of the Wiener-system LM solver.
/// Rationale: Ported faithfully: the Fortran swaps R's rows into its lower
/// triangle, rotates in place (MB04OW), solves (NF01BR) and swaps back.
/// Reference: Req: SSS-NF01BQ, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn nf01bq(
    cond: Nf01brCond,
    st: usize,
    bn: usize,
    bsn: usize,
    mut r: MatMut<'_, f64>,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    ranks: &mut [usize],
    tol: f64,
) -> Result<Nf01bq> {
    let nths = bn * bsn;
    let n = nths + st;
    let full = bn <= 1 || bsn == 0;
    let nc = if full { n } else { bsn + st };
    if r.nrows() != n || r.ncols() != nc {
        return Err(Error::IllegalArgument("R"));
    }
    if ipvt.len() != n || ipvt.iter().any(|&l| l >= n) {
        return Err(Error::IllegalArgument("IPVT"));
    }
    if diag.len() != n || qtb.len() != n {
        return Err(Error::IllegalArgument("DIAG"));
    }
    if ranks.len() < nf01br_nranks(st, bn, bsn) {
        return Err(Error::IllegalArgument("RANKS"));
    }
    if n == 0 {
        return Ok(Nf01bq { x: vec![], sdiag: vec![], z: vec![], s: Mat::zeros(0, 0) });
    }
    if full {
        let rc = match cond {
            Nf01brCond::Estimate => RankCond::Estimate,
            Nf01brCond::ZeroDiag => RankCond::ZeroDiagonal,
            Nf01brCond::Use => RankCond::Use(ranks[0]),
        };
        let o = mb02yd(rc, r, ipvt, diag, qtb, tol)?;
        ranks[0] = o.rank;
        return Ok(Nf01bq { x: o.x, sdiag: o.sdiag, z: o.z, s: Mat::zeros(0, 0) });
    }
    let mut x = vec![0.0; n];
    // Save the diagonal in x and copy the upper triangles of the R_k into
    // their lower triangles (loops 10-30); the L_k go to `ls` (ST-by-NTHS).
    let mut ls = Mat::<f64>::zeros(st, nths);
    let mut i = 0;
    for _ in 0..bn {
        for j in 0..bsn {
            x[i] = r[(i, j)];
            for k in 0..bsn - j {
                r[(i + k, j)] = r[(i, j + k)];
            }
            i += 1;
        }
    }
    for j in bsn..nc {
        for k in 0..nths {
            ls[(j - bsn, k)] = r[(k, j)];
        }
        x[i] = r[(i, j)];
        for k in 0..nc - j {
            r[(i + k, j)] = r[(i, j + k)];
        }
        i += 1;
    }
    let mut qb = qtb.to_vec();
    let mut sdiag = vec![0.0; n];
    // Eliminate D row by row (loop 50); 0-based j, 1-based ibsn as in the Fortran.
    let mut ibsn = 0usize;
    for j in 0..n {
        ibsn += 1;
        let ic = ibsn - 1;
        let l = ipvt[j];
        let j1 = j + 1;
        if diag[l] != 0.0 {
            let mut d = Col::<f64>::zeros(1);
            if j1 <= nths {
                // MB04OW(BSN-IBSN+1, ST, 1, R(J,IBSN), R(NTHS+1,BSN+1), ...)
                let mm = bsn - ibsn + 1;
                let mut xv = Col::<f64>::zeros(mm + st);
                xv[0] = diag[l];
                let (top, bot) = r.as_mut().split_at_row_mut(nths);
                let a = top.submatrix_mut(j, ic, mm, mm + st);
                let t = bot.submatrix_mut(0, bsn, st, st);
                let (qa, qc) = qb.split_at_mut(nths);
                let b = MatMut::from_column_major_slice_mut(&mut qa[j..j + mm], mm, 1);
                let c = MatMut::from_column_major_slice_mut(&mut qc[..st], st, 1);
                mb04ow(a, t, xv.as_mut(), b, c, d.as_mut())?;
                if j1 < nths && ibsn == bsn {
                    ibsn = 0;
                }
            } else {
                // MB04OW(0, N-J+1, 1, -, R(J,IBSN), ...)
                let nt = n - j;
                let mut xv = Col::<f64>::zeros(nt);
                xv[0] = diag[l];
                let t = r.as_mut().submatrix_mut(j, ic, nt, nt);
                let mut a0 = Mat::<f64>::zeros(0, nt);
                let mut b0 = Mat::<f64>::zeros(0, 1);
                let c = MatMut::from_column_major_slice_mut(&mut qb[j..n], nt, 1);
                mb04ow(a0.as_mut(), t, xv.as_mut(), b0.as_mut(), c, d.as_mut())?;
            }
        } else if j1 < nths && ibsn == bsn {
            ibsn = 0;
        }
        sdiag[j] = r[(j, ic)];
    }
    nf01br(cond, Uplo::Upper, Trans::No, st, bn, bsn, r.as_ref(), None, None, &mut qb, ranks, tol)?;
    // Swap S into the lower triangles and restore R (loops 60-80).
    let mut i = 0;
    for _ in 0..bn {
        for j in 0..bsn {
            r[(i, j)] = x[i];
            for k in 0..bsn - j {
                let t = r[(i, j + k)];
                r[(i, j + k)] = r[(i + k, j)];
                r[(i + k, j)] = t;
            }
            i += 1;
        }
    }
    for j in bsn..nc {
        for k in 0..nths {
            std::mem::swap(&mut r[(k, j)], &mut ls[(j - bsn, k)]);
        }
        r[(i, j)] = x[i];
        for k in 0..nc - j {
            let t = r[(i, j + k)];
            r[(i, j + k)] = r[(i + k, j)];
            r[(i + k, j)] = t;
        }
        i += 1;
    }
    for j in 0..n {
        x[ipvt[j]] = qb[j];
    }
    Ok(Nf01bq { x, sdiag, z: qb, s: ls })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Expand the compressed R (bn = 2, bsn = 2, st = 1) to full 5x5.
    fn full_r(rc: &Mat<f64>) -> Mat<f64> {
        let mut f = Mat::<f64>::zeros(5, 5);
        for i in 0..5 {
            for j in 0..3 {
                let col = if i < 4 { if j < 2 { (i / 2) * 2 + j } else { 4 } } else { 4 };
                if (i < 4 && j < 2 && col >= i) || (i < 4 && j == 2) || (i == 4 && j == 2) {
                    f[(i, col)] = rc[(i, j)];
                }
            }
        }
        f
    }

    #[test]
    fn matches_full_qrsolv() {
        let rc = mat![[2.0, 0.5, 0.3], [0.0, 1.5, -0.2], [1.8, -0.4, 0.6], [0.0, 1.2, 0.1], [0.0, 0.0, 1.7]];
        let rf = full_r(&rc);
        let ipvt = [2usize, 0, 4, 1, 3];
        let diag = [0.7, 1.1, 0.0, 0.4, 0.9];
        let qtb = [1.0, -2.0, 0.5, 0.3, -1.0];
        let mut r = rc.clone();
        let mut ranks = [0usize; 3];
        let o = nf01bq(Nf01brCond::ZeroDiag, 1, 2, 2, r.as_mut(), &ipvt, &diag, &qtb, &mut ranks, 0.0).unwrap();
        assert_eq!(ranks, [2, 2, 1]);
        let mut rf2 = rf.clone();
        let g = mb02yd(RankCond::ZeroDiagonal, rf2.as_mut(), &ipvt, &diag, &qtb, 0.0).unwrap();
        for i in 0..5 {
            assert!((o.x[i] - g.x[i]).abs() < 1e-13, "{:?} {:?}", o.x, g.x);
            assert!((o.sdiag[i] - g.sdiag[i]).abs() < 1e-13);
        }
        // Upper parts of R unchanged.
        for i in 0..5 {
            for j in 0..3 {
                let keep = (i < 4 && (j == 2 || j >= i % 2)) || (i == 4 && j == 2);
                if keep {
                    assert_eq!(r[(i, j)], rc[(i, j)], "({i},{j})");
                }
            }
        }
        assert!(nf01bq(Nf01brCond::ZeroDiag, 1, 2, 2, r.as_mut(), &ipvt[..4], &diag, &qtb, &mut ranks, 0.0).is_err());
    }
}
