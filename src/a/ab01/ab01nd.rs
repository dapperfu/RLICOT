//! AB01ND: controllable realization for multi-input systems (SSS-AB01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::Ab01mdJobz;
use crate::error::{Error, Result};
use crate::la::aux::{dlacpy, EPS};
use crate::la::dorgqr::dorgqr;
use crate::la::dormqr::dormqr;
use crate::m::mb01::{mb01pd, MatType, ScaleDir};
use crate::m::mb03::mb03oy;
use crate::types::{Part, Side, Trans};
use faer::{Col, Mat, MatMut};

/// Result of [`ab01nd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab01nd {
    /// Order of the controllable part.
    pub ncont: usize,
    /// Controllability index of the controllable part (number of staircase blocks).
    pub indcon: usize,
    /// Orders of the diagonal blocks of the staircase form (length `indcon`).
    pub nblk: Vec<usize>,
    /// `n x n` Z (`Identity`), reflector vectors below its diagonal
    /// (`Factored`, other entries zero), or `0 x 0` (`None`).
    pub z: Mat<f64>,
    /// Scalar factors of the elementary reflectors (length `n`).
    pub tau: Col<f64>,
}

/// AB01ND: reduce `(a, b)` (A `n x n`, B `n x m`) to orthogonal staircase
/// form `Z'*A*Z`, `Z'*B = [Bc; 0]`, whose leading `ncont x ncont` block is
/// block upper Hessenberg with full-row-rank subdiagonal blocks.
/// `tol > 0` is the rank tolerance; otherwise `n*n*EPS` is used.
/// Purpose: Staircase form and controllable subspace of a multi-input system.
/// Rationale: Ported faithfully because Z and TAU are returned in LAPACK reflector form.
/// Reference: Req: SSS-AB01ND, plans/20261218_173616_complete-slicot-port.md
pub fn ab01nd(jobz: Ab01mdJobz, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, tol: f64) -> Result<Ab01nd> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let ljobz = jobz != Ab01mdJobz::None;
    let zn = if ljobz { n } else { 0 };
    let mut out = Ab01nd { ncont: 0, indcon: 0, nblk: Vec::new(), z: Mat::zeros(zn, zn), tau: Col::zeros(n) };
    let anorm = a.as_ref().norm_max();
    let bnorm = b.as_ref().norm_max();
    if n.min(m) == 0 || bnorm == 0.0 {
        if jobz == Ab01mdJobz::Identity {
            out.z = Mat::identity(n, n);
        }
        return Ok(out);
    }
    mb01pd(ScaleDir::Scale, MatType::General, anorm, &[], a.as_mut())?;
    mb01pd(ScaleDir::Scale, MatType::General, bnorm, &[], b.as_mut())?;
    let fnrm = b.as_ref().norm_l2().hypot(a.as_ref().norm_l2());
    let toldef = if tol <= 0.0 { (n * n) as f64 * EPS } else { tol };

    let mut nblk = vec![0usize; n + 1];
    let (mut ni, mut ncont, mut indcon) = (0usize, 0usize, 0usize);
    let (mut itau, mut ncrt, mut mcrt, mut iqr) = (0usize, n, m, 0usize);
    loop {
        let qr = mb03oy(b.as_mut().submatrix_mut(iqr, 0, ncrt, mcrt), toldef, fnrm)?;
        let rank = qr.rank;
        if rank == 0 {
            break;
        }
        let nj = ni;
        ni = ncont;
        ncont += rank;
        indcon += 1;
        nblk[indcon - 1] = rank;
        let tau = &qr.tau[..rank];
        {
            let v = b.as_ref().submatrix(iqr, 0, ncrt, rank);
            dormqr(Side::Left, Trans::Yes, v, tau, a.as_mut().submatrix_mut(ni, ni, ncrt, ncrt));
            dormqr(Side::Right, Trans::No, v, tau, a.as_mut().submatrix_mut(0, ni, n, ncrt));
        }
        if ljobz && ncrt > 1 {
            let cols = rank.min(ncrt - 1);
            dlacpy(
                Part::Lower,
                b.as_ref().submatrix(iqr + 1, 0, ncrt - 1, cols),
                out.z.as_mut().submatrix_mut(ni + 1, itau, ncrt - 1, cols),
            );
        }
        for j in 0..rank {
            for i in j + 1..rank {
                b[(iqr + i, j)] = 0.0;
            }
        }
        if indcon == 1 {
            // Backward permutation: column j moves to column jpvt[j].
            let blk = b.as_ref().submatrix(iqr, 0, rank, m).to_owned();
            for j in 0..m {
                b.as_mut().submatrix_mut(iqr, qr.jpvt[j], rank, 1).copy_from(blk.as_ref().submatrix(0, j, rank, 1));
            }
            iqr = rank;
        } else {
            for j in 0..mcrt {
                for i in 0..rank {
                    a[(ni + i, nj + qr.jpvt[j])] = b[(iqr + i, j)];
                }
            }
        }
        out.tau.as_mut().subrows_mut(itau, rank).copy_from(&faer::ColRef::from_slice(tau));
        itau += rank;
        if rank == ncrt {
            break;
        }
        mcrt = rank;
        ncrt -= rank;
        for j in 0..mcrt {
            for i in 0..ncrt {
                b[(iqr + i, j)] = a[(ncont + i, ni + j)];
                a[(ncont + i, ni + j)] = 0.0;
            }
        }
    }
    if jobz == Ab01mdJobz::Identity {
        let k = itau.max(1);
        let t = out.tau.as_ref().subrows(0, k).to_owned();
        dorgqr(out.z.as_mut(), t.as_ref());
    }
    for j in 0..m {
        for i in iqr..n {
            b[(i, j)] = 0.0;
        }
    }
    for j in itau..n {
        out.tau[j] = 0.0;
    }
    let nbl = if indcon < n {
        nblk[indcon] = n - ncont;
        indcon + 1
    } else {
        0
    };
    mb01pd(ScaleDir::Undo, MatType::Hessenberg, anorm, &nblk[..nbl], a.as_mut())?;
    let nb1 = nblk[0];
    mb01pd(ScaleDir::Undo, MatType::General, bnorm, &[], b.as_mut().subrows_mut(0, nb1))?;
    out.ncont = ncont;
    out.indcon = indcon;
    nblk.truncate(indcon);
    out.nblk = nblk;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn staircase_is_similarity() {
        let a0 = mat![[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 1.0], [0.0, 0.0, 5.0, 0.0], [1.0, 0.0, 0.0, 2.0]];
        let b0 = mat![[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let r = ab01nd(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 3);
        assert_eq!(r.nblk.iter().sum::<usize>(), 3);
        let zaz = r.z.transpose() * &a0 * &r.z;
        assert!((&zaz - &a).norm_max() < 1e-12);
        let zb = r.z.transpose() * &b0;
        assert!((&zb - &b).norm_max() < 1e-12);
        let mut b = Mat::<f64>::zeros(4, 2);
        let r = ab01nd(Ab01mdJobz::Factored, a.as_mut(), b.as_mut(), 0.0).unwrap();
        assert_eq!((r.ncont, r.indcon), (0, 0));
    }

    #[test]
    fn bad_shape() {
        let mut a = Mat::<f64>::zeros(2, 3);
        let mut b = Mat::<f64>::zeros(2, 1);
        assert!(ab01nd(Ab01mdJobz::None, a.as_mut(), b.as_mut(), 0.0).is_err());
    }
}
