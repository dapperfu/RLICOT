//! AB08NX: reduce a compound system matrix to one with D' of full row rank (SSS-AB08NX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dlarf::dlarf;
use crate::la::dorm2r::dorm2r;
use crate::m::mb03::{mb03oy, mb03py};
use crate::m::mb04::mb04id;
use crate::types::{Part, Side, Trans};
use faer::{Col, MatMut};

/// Scalar outputs of [`ab08nx`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ab08nx {
    /// Normal rank of the transfer function matrix.
    pub mu: usize,
    /// Order of the reduced system (number of finite zeros if D' is invertible).
    pub nu: usize,
    /// Number of left Kronecker indices.
    pub nkrol: usize,
}

/// AB08NX: from the `(n+p) x (m+n)` compound matrix `abcd = [B A; D C]`
/// extract the `(nu+mu) x (m+nu)` reduced matrix `[B' A'; D' C']` (left in
/// the leading part of `abcd`) with the same transmission zeros and D' of
/// full row rank. `ro`/`sigma` are `p`/`0` for the original system and
/// `max(p-m,0)`/`m` for the pertransposed one; on exit they hold the last
/// rank and sigma. `ninfz`, `infz` (length >= n) and `kronl` (length >= n+1)
/// accumulate infinite zero and left Kronecker index counts across calls
/// (zero them before the first call). `tol` is the rank-decision tolerance in
/// [0, 1], `svlmax >= 0` an estimate of the largest singular value of ABCD.
/// Purpose: Rank-reduction step of the system zero computation (AB08ND).
/// Rationale: Ported faithfully, since the reduced matrix and indices depend on
/// the exact reflector sequence of the Fortran.
/// Reference: Req: SSS-AB08NX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab08nx(
    n: usize,
    m: usize,
    p: usize,
    ro: &mut usize,
    sigma: &mut usize,
    svlmax: f64,
    mut abcd: MatMut<'_, f64>,
    ninfz: &mut usize,
    infz: &mut [usize],
    kronl: &mut [usize],
    tol: f64,
) -> Result<Ab08nx> {
    if *ro != p && *ro != p.saturating_sub(m) {
        return Err(Error::IllegalArgument("RO"));
    }
    if *sigma != 0 && *sigma != m {
        return Err(Error::IllegalArgument("SIGMA"));
    }
    if svlmax < 0.0 || svlmax.is_nan() {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    if abcd.nrows() < n + p || abcd.ncols() < m + n {
        return Err(Error::IllegalArgument("ABCD"));
    }
    if infz.len() < n {
        return Err(Error::IllegalArgument("INFZ"));
    }
    if kronl.len() < n + 1 {
        return Err(Error::IllegalArgument("KRONL"));
    }
    // `sig` mirrors the 1-based Fortran SIGMA; `iz` and `ik` are 1-based too.
    let mut sig = *sigma;
    let (mut mu, mut nu, mut iz, mut ik, mut nkrol) = (p, n, 0usize, 1usize, 0usize);
    while mu != 0 {
        let mut ro1 = *ro;
        let mnu = m + nu;
        if m > 0 {
            let irow = nu; // 0-based NU+1
            let m1;
            if sig == 0 {
                sig = 1;
                m1 = 0;
            } else {
                ro1 += 1;
                m1 = sig - 1;
                if m1 > 0 {
                    let rows = *ro + m1;
                    let blk = abcd.as_mut().submatrix_mut(irow, 0, rows, mnu);
                    let (a, b) = blk.split_at_col_mut(m1);
                    mb04id(m1 - 1, a, b.subcols_mut(0, mnu - m1))?;
                    dlaset(Part::Lower, 0.0, 0.0, abcd.as_mut().submatrix_mut(irow + 1, 0, rows - 1, m1));
                }
            }
            let (r0, c0, nc) = (nu + sig - 1, sig - 1, m - m1);
            let qr = mb03oy(abcd.as_mut().submatrix_mut(r0, c0, ro1, nc), tol, svlmax)?;
            // Forward column permutation of B and the leading part of D.
            let old = abcd.as_ref().submatrix(0, c0, nu + m1, nc).to_owned();
            for j in 0..nc {
                abcd.as_mut().submatrix_mut(0, c0 + j, nu + m1, 1).copy_from(old.as_ref().submatrix(0, qr.jpvt[j], nu + m1, 1));
            }
            let rank = qr.rank;
            if rank > 0 {
                let v = abcd.as_ref().submatrix(r0, c0, ro1, rank).to_owned();
                dorm2r(Side::Left, Trans::Yes, v.as_ref(), &qr.tau[..rank], abcd.as_mut().submatrix_mut(r0, m, ro1, nu));
                if ro1 > 1 {
                    let k = (ro1 - 1).min(rank);
                    dlaset(Part::Lower, 0.0, 0.0, abcd.as_mut().submatrix_mut(r0 + 1, c0, ro1 - 1, k));
                }
                ro1 -= rank;
            }
        }
        let tau = ro1;
        sig = mu - tau;
        if iz > 0 {
            infz[iz - 1] += *ro - tau;
            *ninfz += iz * (*ro - tau);
        }
        if ro1 == 0 {
            break;
        }
        iz += 1;
        if nu == 0 {
            mu = sig;
            *ro = 0;
        } else {
            let i1 = nu + sig;
            let mntau = tau.min(nu);
            let rq = mb03py(abcd.as_mut().submatrix_mut(i1, m, tau, nu), tol, svlmax)?;
            let rank = rq.rank;
            if rank > 0 {
                for pass in 0..2 {
                    let mut irow = i1 + tau - 1;
                    let mut n1 = nu;
                    for t in (mntau - rank..mntau).rev() {
                        let mut v = Col::<f64>::zeros(n1);
                        for j in 0..n1 - 1 {
                            v[j] = abcd[(irow, m + j)];
                        }
                        v[n1 - 1] = 1.0;
                        if pass == 0 {
                            dlarf(Side::Right, v.as_ref(), rq.tau[t], abcd.as_mut().submatrix_mut(0, m, i1, n1));
                        } else {
                            dlarf(Side::Left, v.as_ref(), rq.tau[t], abcd.as_mut().submatrix_mut(0, 0, n1, m + n1));
                        }
                        irow -= 1;
                        n1 -= 1;
                    }
                }
                dlaset(Part::Full, 0.0, 0.0, abcd.as_mut().submatrix_mut(i1 + tau - rank, m, rank, nu - rank));
                if rank > 1 {
                    dlaset(Part::Lower, 0.0, 0.0, abcd.as_mut().submatrix_mut(i1 + tau - rank + 1, m + nu - rank, rank - 1, rank - 1));
                }
            }
            *ro = rank;
        }
        kronl[ik - 1] += tau - *ro;
        nkrol += kronl[ik - 1];
        ik += 1;
        nu -= *ro;
        mu = sig + *ro;
        if *ro == 0 {
            break;
        }
    }
    *sigma = sig;
    Ok(Ab08nx { mu, nu, nkrol })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn run(abcd: &mut faer::Mat<f64>, n: usize) -> (Ab08nx, usize) {
        let (mut ro, mut sigma, mut ninfz) = (1, 0, 0);
        let mut infz = vec![0; n];
        let mut kronl = vec![0; n + 1];
        let svlmax = abcd.norm_l2();
        let r = ab08nx(n, 1, 1, &mut ro, &mut sigma, svlmax, abcd.as_mut(), &mut ninfz, &mut infz, &mut kronl, 1e-12)
            .unwrap();
        (r, ninfz)
    }

    #[test]
    fn siso_zero_counts() {
        // [B A; D C] for 1/s^2: no finite zeros, normal rank 1.
        let mut abcd = mat![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (r, ninfz) = run(&mut abcd, 2);
        assert_eq!((r.mu, r.nu), (1, 0));
        assert_eq!(ninfz, 2); // one infinite zero of degree 2
        // (s+1)/s^2: one finite zero at -1.
        let mut abcd = mat![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]];
        let (r, _) = run(&mut abcd, 2);
        assert_eq!((r.mu, r.nu), (1, 1));
        // Reduced D' is nonzero and A' - B' D'^-1 C' has eigenvalue -1.
        let (b, a, d, c) = (abcd[(0, 0)], abcd[(0, 1)], abcd[(1, 0)], abcd[(1, 1)]);
        assert!(d.abs() > 1e-12);
        assert!((a - b * c / d + 1.0).abs() < 1e-12);
    }
}
