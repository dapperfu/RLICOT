//! MD03BY: Levenberg-Marquardt parameter for a trust-region step from the
//! pivoted QR factorization of the Jacobian (SSS-MD03BY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dnrm2::dnrm2;
use crate::la::dtrsv::dtrsv;
use crate::la::level1::ddot;
use crate::la::level2::dtrmv;
use crate::m::mb02::{mb02yd, RankCond};
use crate::m::mb03::{mb03od, JobQr};
use crate::types::{Diag, Trans, Uplo};
use faer::{Col, MatMut};

/// Output of [`md03by`].
#[derive(Debug, Clone, PartialEq)]
pub struct Md03by {
    /// Final Levenberg-Marquardt parameter.
    pub par: f64,
    /// Numerical rank of S (of R when no iteration was needed).
    pub rank: usize,
    /// Least squares solution of `A*x = b, sqrt(par)*D*x = 0`.
    pub x: Vec<f64>,
    /// `-R*P'*x`.
    pub rx: Vec<f64>,
    /// Diagonal of S (Fortran DWORK(1:N)); the diagonal of R when par = 0.
    pub sdiag: Vec<f64>,
}

/// MD03BY: given `A*P = Q*R` (n x n upper triangular `r`, zero-based
/// permutation `ipvt`), the nonzero diagonal `diag` of D, `qtb` = first n
/// entries of `Q'*b`, the bound `delta > 0` and an initial `par >= 0`,
/// find `par` such that `x` solving `A*x = b, sqrt(par)*D*x = 0` has
/// `|D*x|` within 10% of `delta` (or `par = 0` with `|D*x| <= 1.1*delta`).
/// `cond` selects how the ranks of R and S are found; `RankCond::Use(r)`
/// gives the rank of R. `tol` is used for `RankCond::Estimate` (<= 0: n*EPS).
/// On exit the strict lower triangle of `r` holds the strict upper triangle
/// of S transposed (of R transposed when par = 0).
///
/// Purpose: Trust-region step of the MD03BD Levenberg-Marquardt solver.
/// Rationale: Faithful port of the MINPACK LMPAR scheme as modified by SLICOT;
/// `RankCond::Use` behaves as the Fortran with LDWORK >= 4*N (S rank estimated).
/// Reference: Req: SSS-MD03BY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn md03by(
    cond: RankCond,
    mut r: MatMut<'_, f64>,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: f64,
    tol: f64,
) -> Result<Md03by> {
    const P1: f64 = 0.1;
    const P001: f64 = 0.001;
    const ITMAX: usize = 10;
    let n = r.nrows();
    if r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if delta <= 0.0 {
        return Err(Error::IllegalArgument("DELTA"));
    }
    if par < 0.0 {
        return Err(Error::IllegalArgument("PAR"));
    }
    if let RankCond::Use(k) = cond {
        if k > n {
            return Err(Error::IllegalArgument("RANK"));
        }
    }
    if ipvt.len() != n || ipvt.iter().any(|&l| l >= n) {
        return Err(Error::IllegalArgument("IPVT"));
    }
    if diag.len() != n || qtb.len() != n {
        return Err(Error::IllegalArgument("DIAG"));
    }
    let mut dmino = 0.0;
    if n > 0 {
        dmino = diag[0];
        for &d in diag {
            if d < dmino {
                dmino = d;
            }
        }
        if diag.contains(&0.0) {
            return Err(Error::IllegalArgument("DIAG"));
        }
    }
    if n == 0 {
        return Ok(Md03by { par: 0.0, rank: 0, x: vec![], rx: vec![], sdiag: vec![] });
    }
    let econd = cond == RankCond::Estimate;
    let ucond = matches!(cond, RankCond::Use(_));
    let dwarf = dlamch(Mach::Underflow);
    let eps = dlamch(Mach::Eps);
    let mut rank = match cond {
        RankCond::Estimate => {
            let temp = if tol <= 0.0 { n as f64 * eps } else { tol };
            mb03od(JobQr::Given, r.as_mut(), &[], temp, 0.0)?.rank
        }
        RankCond::ZeroDiagonal => {
            let mut j = 0;
            while j < n && r[(j, j)] != 0.0 {
                j += 1;
            }
            j
        }
        RankCond::Use(k) => k,
    };
    let mut rx = Col::<f64>::zeros(n);
    for j in 0..rank {
        rx[j] = qtb[j];
    }
    dtrsv(Uplo::Upper, Trans::No, Diag::NonUnit, r.as_ref().submatrix(0, 0, rank, rank), rx.as_mut().subrows_mut(0, rank));
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[ipvt[j]] = rx[j];
    }
    let mut iter = 0;
    let mut dw = Col::<f64>::from_fn(n, |j| diag[j] * x[j]);
    let mut dxnorm = dnrm2(dw.as_ref());
    let mut fp = dxnorm - delta;
    let mut par = par;
    let mut sdiag = vec![0.0; n];
    let mut z = vec![0.0; n];
    if fp > P1 * delta {
        // `None` stands for CONDL = 'U' with the current rank.
        let (mut condl, toldef) = if ucond { (Some(RankCond::Estimate), n as f64 * eps) } else { (Some(cond), tol) };
        let parl0;
        if rank == n {
            for j in 0..n {
                let l = ipvt[j];
                rx[j] = diag[l] * (dw[l] / dxnorm);
            }
            dtrsv(Uplo::Upper, Trans::Yes, Diag::NonUnit, r.as_ref(), rx.as_mut());
            let temp = dnrm2(rx.as_ref());
            parl0 = ((fp / delta) / temp) / temp;
            if dmino > 0.0 {
                condl = None;
            }
        } else {
            parl0 = 0.0;
        }
        let mut parl = parl0;
        for j in 0..n {
            let l = ipvt[j];
            rx[j] = ddot(r.as_ref().col(j).subrows(0, j + 1), Col::from_fn(j + 1, |i| qtb[i]).as_ref()) / diag[l];
        }
        let gnorm = dnrm2(rx.as_ref());
        let mut paru = gnorm / delta;
        if paru == 0.0 {
            paru = dwarf / delta.min(P1) / P001;
        }
        par = par.max(parl);
        par = par.min(paru);
        if par == 0.0 {
            par = gnorm / dxnorm;
        }
        loop {
            iter += 1;
            if par == 0.0 {
                par = dwarf.max(P001 * paru);
            }
            let temp = par.sqrt();
            let sd: Vec<f64> = diag.iter().map(|d| temp * d).collect();
            let c = condl.unwrap_or(RankCond::Use(rank));
            let res = mb02yd(c, r.as_mut(), ipvt, &sd, qtb, toldef)?;
            rank = res.rank;
            x = res.x;
            sdiag = res.sdiag;
            z = res.z;
            dw = Col::from_fn(n, |j| diag[j] * x[j]);
            dxnorm = dnrm2(dw.as_ref());
            let temp = fp;
            fp = dxnorm - delta;
            if fp.abs() > P1 * delta && (parl != 0.0 || fp > temp || temp >= 0.0) && iter < ITMAX {
                for j in 0..rank {
                    let l = ipvt[j];
                    rx[j] = diag[l] * (dw[l] / dxnorm);
                }
                for j in rank..n {
                    rx[j] = 0.0;
                }
                // DTRSV('Lower', 'No transpose') with S' (diagonal sdiag, strict lower part of r).
                for j in 0..rank {
                    if rx[j] != 0.0 {
                        rx[j] /= sdiag[j];
                        let t = rx[j];
                        for i in j + 1..rank {
                            rx[i] -= t * r[(i, j)];
                        }
                    }
                }
                let temp = dnrm2(rx.as_ref().subrows(0, rank));
                let parc = ((fp / delta) / temp) / temp;
                if fp > 0.0 {
                    parl = parl.max(par);
                } else if fp < 0.0 {
                    paru = paru.min(par);
                }
                par = parl.max(par + parc);
                continue;
            }
            break;
        }
    }
    if econd && iter > 0 {
        for j in 0..n {
            rx[j] = -z[j];
        }
        dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, r.as_ref(), rx.as_mut());
    } else {
        for j in 0..n {
            rx[j] = 0.0;
            let xl = x[ipvt[j]];
            for i in 0..=j {
                rx[i] += -xl * r[(i, j)];
            }
        }
    }
    if iter == 0 {
        par = 0.0;
        for j in 0..n {
            sdiag[j] = r[(j, j)];
            for i in j + 1..n {
                r[(i, j)] = r[(j, i)];
            }
        }
    }
    Ok(Md03by { par, rank, x, rx: (0..n).map(|j| rx[j]).collect(), sdiag })
}
