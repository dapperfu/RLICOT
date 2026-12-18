//! TB03AY: column blocks of the polynomial matrix V(s) for TB03AD.
//! Reference: Req: SSS-TB03AY, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrsm::dtrsm;
use crate::la::level3::dgemm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// TB03AY: compute the `PWORK x NR` polynomial matrix `V(s)` one column block
/// `V:L-1(s)` at a time, `L = INDBLK, ..., 1`, from the staircase matrix `a`
/// (`NR x NR`) with block sizes `nblk` (`INDBLK = nblk.len()`).
///
/// `vcoeff[k]` and `pcoeff[k]`, `k = 0..=INDBLK`, are the coefficient
/// matrices of `s^k`-ordered polynomials (Fortran `VCOEFF(.,.,K+1)`,
/// `PCOEFF(.,.,K+1)`): on entry the last column block of `V(s)` must be set;
/// on exit `vcoeff` holds `V(s)` and the leading `NBLK(1) x NBLK(1)` parts
/// of `pcoeff` hold `Wbar(s)` of the final stage. Each `vcoeff[k]` needs at
/// least `max(nblk)` rows and `NR` columns, each `pcoeff[k]` at least
/// `max(nblk)` rows and columns.
///
/// Errors: `Computation { info: i }` if the `i`-th diagonal entry of an upper
/// triangular superdiagonal block of `a` is zero.
pub fn tb03ay(a: MatRef<'_, f64>, nblk: &[usize], vcoeff: &mut [Mat<f64>], pcoeff: &mut [Mat<f64>]) -> Result<()> {
    let nr = a.nrows();
    let indblk = nblk.len();
    let inplus = indblk + 1;
    let maxb = nblk.iter().copied().max().unwrap_or(0);
    if a.ncols() < nr || nblk.iter().sum::<usize>() != nr {
        return Err(Error::IllegalArgument("NBLK"));
    }
    if vcoeff.len() < inplus || vcoeff[..inplus].iter().any(|v| v.nrows() < maxb || v.ncols() < nr) {
        return Err(Error::IllegalArgument("VCOEFF"));
    }
    if pcoeff.len() < inplus || pcoeff[..inplus].iter().any(|p| p.nrows() < maxb || p.ncols() < maxb) {
        return Err(Error::IllegalArgument("PCOEFF"));
    }
    // Fortran indices kept 1-based: blk(k) = NBLK(K), coefficient K at [K-1].
    let blk = |k: usize| nblk[k - 1];
    let mut joff = nr;
    for l in 1..=indblk {
        let lwork = inplus - l;
        let ncol = blk(lwork);
        joff -= ncol;
        let lstart = joff;
        let mut lstop = joff;
        // W(s) = V2(s) * A2 into the top left of P(s).
        for k in lwork + 1..=inplus {
            let nrow = blk(k - 1);
            lstop += nrow;
            let w = lstop - lstart;
            dgemm(
                Trans::No,
                Trans::No,
                1.0,
                vcoeff[k - 1].as_ref().submatrix(0, lstart, nrow, w),
                a.submatrix(lstart, joff, w, ncol),
                0.0,
                pcoeff[k - 1].as_mut().submatrix_mut(0, 0, nrow, ncol),
            );
        }
        // Wbar(s) = s * V:L(s) - W(s).
        let mut nrow = ncol;
        for k in lwork..=indblk {
            for j in 0..ncol {
                for i in 0..nrow {
                    pcoeff[k - 1][(i, j)] = vcoeff[k][(i, joff + j)] - pcoeff[k - 1][(i, j)];
                }
            }
            nrow = blk(k);
        }
        for j in 0..ncol {
            for i in 0..nrow {
                pcoeff[inplus - 1][(i, j)] = -pcoeff[inplus - 1][(i, j)];
            }
        }
        if lwork != 1 {
            let ioff = joff - blk(lwork - 1);
            for i in 0..ncol {
                if a[(ioff + i, joff + i)] == 0.0 {
                    return Err(Error::Computation { info: (i + 1) as i32, reason: "a superdiagonal block of A is singular" });
                }
            }
            let r = a.submatrix(ioff, joff, ncol, ncol);
            let mut nrow = blk(lwork);
            for k in lwork..=inplus {
                let mut v = vcoeff[k - 1].as_mut().submatrix_mut(0, ioff, nrow, ncol);
                v.copy_from(pcoeff[k - 1].as_ref().submatrix(0, 0, nrow, ncol));
                dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, r, v);
                if k < inplus {
                    nrow = blk(k);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn two_blocks_scalar() {
        // NR = 2, NBLK = [1, 1], A = [[a11, r], [a21, a22]].
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut v = vec![Mat::<f64>::zeros(1, 2); 3];
        let mut p = vec![Mat::<f64>::zeros(1, 1); 3];
        v[2][(0, 1)] = 1.0; // leading coefficient of the last block, as TB03AD sets it
        tb03ay(a.as_ref(), &[1, 1], &mut v, &mut p).unwrap();
        // Values traced by hand through the Fortran loops.
        assert_eq!((v[1][(0, 0)], v[2][(0, 0)]), (0.5, -2.0));
        assert_eq!((p[0][(0, 0)], p[1][(0, 0)], p[2][(0, 0)]), (0.5, -2.5, -1.0));
    }

    #[test]
    fn singular_block() {
        let a = mat![[1.0, 0.0], [3.0, 4.0]];
        let mut v = vec![Mat::<f64>::zeros(1, 2); 3];
        let mut p = vec![Mat::<f64>::zeros(1, 1); 3];
        let r = tb03ay(a.as_ref(), &[1, 1], &mut v, &mut p);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
    }
}
