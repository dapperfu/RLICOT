//! TB01UD: controllable realization of a multi-input system in orthogonal canonical form (SSS-TB01UD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb01zd::JobZ;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlange::{dlange, Norm};
use crate::la::dormqr::dormqr;
use crate::la::dorgqr::dorgqr;
use crate::m::mb01::{mb01pd, MatType, ScaleDir};
use crate::m::mb03::mb03oy;
use crate::types::{Side, Trans};
use faer::{Mat, MatMut};

/// Result of [`tb01ud`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb01ud {
    /// Order of the controllable realization.
    pub ncont: usize,
    /// Controllability index of the controllable part.
    pub indcon: usize,
    /// Orders of the `indcon` diagonal blocks of Acont.
    pub nblk: Vec<usize>,
    /// `n x n` Z (or its factored form) per [`JobZ`]; `0 x 0` for `JobZ::None`.
    pub z: Mat<f64>,
    /// Scalar factors of the reflectors (length `n`, trailing entries zero).
    pub tau: Vec<f64>,
}

/// TB01UD: reduce `(A, B, C)` (`a` is `n x n`, `b` is `n x m`, `c` is
/// `p x n`) to `(Z^T A Z, Z^T B, C Z)` where the leading `ncont x ncont`
/// part of A is upper block Hessenberg with full-row-rank subdiagonal
/// blocks and B is zero below its first `nblk[0]` rows.
///
/// `tol > 0` is the lower bound on the reciprocal condition number used in
/// the MB03OY rank decisions; `tol <= 0` uses `N*N*EPS`.
/// Reference: Req: SSS-TB01UD, plans/20261218_173616_complete-slicot-port.md
pub fn tb01ud(
    jobz: JobZ,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Tb01ud> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let zdim = if jobz == JobZ::None { 0 } else { n };
    let mut z = Mat::<f64>::zeros(zdim, zdim);
    let mut tau = vec![0.0; n];
    let anorm = dlange(Norm::Max, a.as_ref());
    let bnorm = dlange(Norm::Max, b.as_ref());
    if n.min(m) == 0 || bnorm == 0.0 {
        if jobz == JobZ::Identity {
            z = Mat::identity(n, n);
        }
        return Ok(Tb01ud { ncont: 0, indcon: 0, nblk: Vec::new(), z, tau });
    }
    mb01pd(ScaleDir::Scale, MatType::General, anorm, &[], a.as_mut())?;
    mb01pd(ScaleDir::Scale, MatType::General, bnorm, &[], b.as_mut())?;
    let mut fnrm = dlange(Norm::Frobenius, b.as_ref()).hypot(dlange(Norm::Frobenius, a.as_ref()));
    let toldef = if tol > 0.0 { tol } else { (n * n) as f64 * EPS };
    if fnrm < toldef {
        fnrm = 1.0;
    }
    let mut nblk: Vec<usize> = Vec::new();
    let (mut ncont, mut ni, mut itau) = (0usize, 0usize, 0usize);
    let (mut ncrt, mut mcrt, mut iqr) = (n, m, 0usize);
    loop {
        let r = mb03oy(b.as_mut().submatrix_mut(iqr, 0, ncrt, mcrt), toldef, fnrm)?;
        let rank = r.rank;
        if rank == 0 {
            break;
        }
        let nj = ni;
        ni = ncont;
        ncont += rank;
        nblk.push(rank);
        let indcon = nblk.len();
        let tk = &r.tau[..rank];
        {
            let v = b.as_ref().submatrix(iqr, 0, ncrt, rank);
            dormqr(Side::Left, Trans::Yes, v, tk, a.as_mut().submatrix_mut(ni, ni, ncrt, ncrt));
            dormqr(Side::Right, Trans::No, v, tk, a.as_mut().submatrix_mut(0, ni, n, ncrt));
            dormqr(Side::Right, Trans::No, v, tk, c.as_mut().submatrix_mut(0, ni, p, ncrt));
        }
        tau[itau..itau + rank].copy_from_slice(tk);
        if jobz != JobZ::None && ncrt > 1 {
            for j in 0..rank.min(ncrt - 1) {
                for i in j..ncrt - 1 {
                    z[(ni + 1 + i, itau + j)] = b[(iqr + 1 + i, j)];
                }
            }
        }
        for j in 0..rank.saturating_sub(1) {
            for i in j..rank - 1 {
                b[(iqr + 1 + i, j)] = 0.0;
            }
        }
        if indcon == 1 {
            // Backward column permutation (DLAPMT with FORWRD = false).
            let old = b.as_ref().submatrix(iqr, 0, rank, m).to_owned();
            for j in 0..m {
                for i in 0..rank {
                    b[(iqr + i, r.jpvt[j])] = old[(i, j)];
                }
            }
            iqr = rank;
        } else {
            for j in 0..mcrt {
                for i in 0..rank {
                    a[(ni + i, nj + r.jpvt[j])] = b[(iqr + i, j)];
                }
            }
        }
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
    if jobz == JobZ::Identity {
        dorgqr(z.as_mut(), faer::ColRef::from_slice(&tau[..itau]));
    }
    for i in iqr..n {
        for j in 0..m {
            b[(i, j)] = 0.0;
        }
    }
    let indcon = nblk.len();
    let mut blocks = nblk.clone();
    if indcon < n {
        blocks.push(n - ncont);
    } else {
        blocks.clear();
    }
    mb01pd(ScaleDir::Undo, MatType::Hessenberg, anorm, &blocks, a.as_mut())?;
    let b1 = if indcon == 0 { n } else { nblk[0] };
    mb01pd(ScaleDir::Undo, MatType::General, bnorm, &[], b.as_mut().subrows_mut(0, b1))?;
    Ok(Tb01ud { ncont, indcon, nblk, z, tau })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn similarity_and_factored_form() {
        let a0 = mat![[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 1.0, 0.0], [0.0, 1.0, 5.0, 0.0], [0.0, 0.0, 0.0, 6.0]];
        let b0 = mat![[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
        let c0 = mat![[1.0, 1.0, 1.0, 1.0]];
        let (mut a, mut b, mut c) = (a0.clone(), b0.clone(), c0.clone());
        let r = tb01ud(JobZ::Identity, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 3);
        assert_eq!(r.nblk, vec![1, 1, 1]);
        let z = &r.z;
        let za = z.transpose() * &a0 * z;
        let zb = z.transpose() * &b0;
        let cz = &c0 * z;
        for i in 0..4 {
            for j in 0..4 {
                assert!((za[(i, j)] - a[(i, j)]).abs() < 1e-12, "A({i},{j})");
            }
            for j in 0..2 {
                assert!((zb[(i, j)] - b[(i, j)]).abs() < 1e-12);
            }
            assert!((cz[(0, i)] - c[(0, i)]).abs() < 1e-12);
        }
        assert_eq!(a[(3, 0)], 0.0);
        let (mut a2, mut b2, mut c2) = (a0.clone(), b0.clone(), c0.clone());
        let mut f = tb01ud(JobZ::Factored, a2.as_mut(), b2.as_mut(), c2.as_mut(), 0.0).unwrap();
        dorgqr(f.z.as_mut(), faer::ColRef::from_slice(&f.tau));
        for i in 0..4 {
            for j in 0..4 {
                assert!((f.z[(i, j)] - z[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn zero_b() {
        let mut a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut b = Mat::<f64>::zeros(2, 1);
        let mut c = mat![[1.0, 0.0]];
        let r = tb01ud(JobZ::Identity, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
        assert_eq!((r.ncont, r.indcon), (0, 0));
        assert_eq!(r.z, Mat::<f64>::identity(2, 2));
    }
}
