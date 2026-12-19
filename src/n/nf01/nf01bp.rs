//! NF01BP: Levenberg-Marquardt parameter for the block structured Jacobian
//! of a Wiener system (SSS-NF01BP).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dnrm2::dnrm2;
use crate::la::level1::ddot;
use crate::la::level2::{dgemv, dtrmv};
use crate::m::mb02::RankCond;
use crate::m::md03::md03by;
use crate::n::nf01::nf01bq::nf01bq;
use crate::n::nf01::nf01br::{nf01br, nf01br_nranks, Nf01brCond};
use crate::types::{Diag, Trans, Uplo};
use faer::{Col, Mat, MatMut};

/// Output of [`nf01bp`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nf01bp {
    /// Final Levenberg-Marquardt parameter.
    pub par: f64,
    /// Least squares solution of `J*x = b, sqrt(par)*D*x = 0`.
    pub x: Vec<f64>,
    /// `-R*P'*x`.
    pub rx: Vec<f64>,
    /// Diagonal of S (Fortran DWORK(1:N)).
    pub sdiag: Vec<f64>,
    /// `(S(1:N-ST, N-ST+1:N))'`, ST-by-(N-ST) (Fortran DWORK(N+1:)), when
    /// `bn > 1` and `bsn > 0`; empty otherwise.
    pub s: Mat<f64>,
}

/// Purpose: NF01BP: find `par` so that `x` solving `J*x = b, sqrt(par)*D*x = 0`
/// has `|D*x|` within 10% of `delta`, for the compressed block R of NF01BS
/// (`bn` blocks of order `bsn`, last block column of width `st`; `r` is
/// N-by-(`bsn+st`) when `bn > 1` and `bsn > 0`, else N-by-N), zero-based
/// permutation `ipvt`, nonzero `diag`, `qtb` = first N entries of `Q'*b`.
/// `ranks` (length `nf01br_nranks`) supplies the ranks of the R_k for
/// `cond = Use` and receives those of the S_k. On exit the strict lower
/// triangles of the diagonal blocks of `r` hold the transposed S_k.
/// Rationale: Faithful port of the Fortran (MINPACK LMPAR scheme with NF01BR/NF01BQ);
/// the full-triangle case calls MD03BY. With `cond = Use`, behaves as the
/// Fortran with enough workspace (S ranks estimated, tolerance N*EPS).
/// Constraints: Fortran BSM is not used and therefore not an argument.
/// Reference: Req: SSS-NF01BP, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn nf01bp(
    cond: Nf01brCond,
    st: usize,
    bn: usize,
    bsn: usize,
    mut r: MatMut<'_, f64>,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: f64,
    ranks: &mut [usize],
    tol: f64,
) -> Result<Nf01bp> {
    const P1: f64 = 0.1;
    const P001: f64 = 0.001;
    const ITMAX: usize = 10;
    let nths = bn * bsn;
    let n = nths + st;
    let full = bn <= 1 || bsn == 0;
    let nc = if full { n } else { bsn + st };
    if r.nrows() != n || r.ncols() != nc {
        return Err(Error::IllegalArgument("R"));
    }
    if delta <= 0.0 {
        return Err(Error::IllegalArgument("DELTA"));
    }
    if par < 0.0 {
        return Err(Error::IllegalArgument("PAR"));
    }
    if ipvt.len() != n || ipvt.iter().any(|&l| l >= n) {
        return Err(Error::IllegalArgument("IPVT"));
    }
    if diag.len() != n || qtb.len() != n {
        return Err(Error::IllegalArgument("DIAG"));
    }
    if diag.contains(&0.0) {
        return Err(Error::IllegalArgument("DIAG"));
    }
    let nrk = nf01br_nranks(st, bn, bsn);
    if ranks.len() < nrk {
        return Err(Error::IllegalArgument("RANKS"));
    }
    let ucond = cond == Nf01brCond::Use;
    if ucond {
        let bad = if full {
            n > 0 && ranks[0] > n
        } else {
            ranks[..bn].iter().any(|&k| k > bsn) || (st > 0 && ranks[bn] > st)
        };
        if bad {
            return Err(Error::IllegalArgument("RANKS"));
        }
    }
    if n == 0 {
        return Ok(Nf01bp { par: 0.0, x: vec![], rx: vec![], sdiag: vec![], s: Mat::zeros(0, 0) });
    }
    let dmino = diag.iter().copied().fold(diag[0], f64::min);
    if full {
        let rc = match cond {
            Nf01brCond::Estimate => RankCond::Estimate,
            Nf01brCond::ZeroDiag => RankCond::ZeroDiagonal,
            Nf01brCond::Use => RankCond::Use(ranks[0]),
        };
        let res = md03by(rc, r, ipvt, diag, qtb, delta, par, tol)?;
        ranks[0] = res.rank;
        return Ok(Nf01bp { par: res.par, x: res.x, rx: res.rx, sdiag: res.sdiag, s: Mat::zeros(0, 0) });
    }
    let dwarf = dlamch(Mach::Underflow);
    // Gauss-Newton direction (least squares solution if R is rank deficient).
    let mut rx: Vec<f64> = qtb.to_vec();
    nf01br(cond, Uplo::Upper, Trans::No, st, bn, bsn, r.as_ref(), None, None, &mut rx, ranks, tol)?;
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[ipvt[j]] = rx[j];
    }
    let mut iter = 0;
    let mut dw: Vec<f64> = (0..n).map(|j| diag[j] * x[j]).collect();
    let nrm = |v: &[f64]| dnrm2(Col::from_fn(v.len(), |i| v[i]).as_ref());
    let mut dxnorm = nrm(&dw);
    let mut fp = dxnorm - delta;
    let mut par = par;
    let mut sdiag = vec![0.0; n];
    let mut s = Mat::<f64>::zeros(st, nths);
    if fp > P1 * delta {
        let rank: usize = ranks[..nrk].iter().sum();
        let (mut condl, toldef) = if ucond { (Nf01brCond::Estimate, n as f64 * dlamch(Mach::Eps)) } else { (cond, tol) };
        let mut parl;
        if rank == n {
            for j in 0..n {
                let l = ipvt[j];
                rx[j] = diag[l] * (dw[l] / dxnorm);
            }
            nf01br(Nf01brCond::Use, Uplo::Upper, Trans::Yes, st, bn, bsn, r.as_ref(), None, None, &mut rx, ranks, tol)?;
            let temp = nrm(&rx);
            parl = ((fp / delta) / temp) / temp;
            if condl != Nf01brCond::Use && dmino > 0.0 {
                condl = Nf01brCond::Use;
            }
        } else {
            parl = 0.0;
        }
        // Upper bound PARU for the zero of the function (loop 70).
        let mut ibsn = 0;
        let mut k = 0;
        for j in 1..=n {
            ibsn += 1;
            let sum = if j <= nths {
                let v = ddot(r.as_ref().col(ibsn - 1).subrows(k, ibsn), Col::from_fn(ibsn, |i| qtb[k + i]).as_ref());
                if j < nths && ibsn == bsn {
                    ibsn = 0;
                    k += bsn;
                }
                v
            } else {
                ddot(r.as_ref().col(ibsn - 1).subrows(0, j), Col::from_fn(j, |i| qtb[i]).as_ref())
            };
            rx[j - 1] = sum / diag[ipvt[j - 1]];
        }
        let gnorm = nrm(&rx);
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
            let res = nf01bq(condl, st, bn, bsn, r.as_mut(), ipvt, &sd, qtb, ranks, toldef)?;
            x = res.x;
            sdiag = res.sdiag;
            s = res.s;
            dw = (0..n).map(|j| diag[j] * x[j]).collect();
            dxnorm = nrm(&dw);
            let temp = fp;
            fp = dxnorm - delta;
            if fp.abs() > P1 * delta && (parl != 0.0 || fp > temp || temp >= 0.0) && iter < ITMAX {
                for j in 0..n {
                    let l = ipvt[j];
                    rx[j] = diag[l] * (dw[l] / dxnorm);
                }
                nf01br(
                    Nf01brCond::Use,
                    Uplo::Lower,
                    Trans::Yes,
                    st,
                    bn,
                    bsn,
                    r.as_ref(),
                    Some(&sdiag),
                    Some(s.as_ref()),
                    &mut rx,
                    ranks,
                    tol,
                )?;
                let temp = nrm(&rx);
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
    // -R*P'*x = -R*z.
    let mut rxc = Col::<f64>::from_fn(n, |j| -x[ipvt[j]]);
    let mut i = 0;
    while i < nths {
        dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, r.as_ref().submatrix(i, 0, bsn, bsn), rxc.as_mut().subrows_mut(i, bsn));
        i += bsn;
    }
    if st > 0 {
        let tail = rxc.as_ref().subrows(nths, st).to_owned();
        dgemv(Trans::No, 1.0, r.as_ref().submatrix(0, bsn, nths, st), tail.as_ref(), 1.0, rxc.as_mut().subrows_mut(0, nths));
        dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, r.as_ref().submatrix(nths, bsn, st, st), rxc.as_mut().subrows_mut(nths, st));
    }
    if iter == 0 {
        par = 0.0;
        let mut i = 0;
        for _ in 0..bn {
            for j in 0..bsn {
                sdiag[i] = r[(i, j)];
                for t in 1..bsn - j {
                    r[(i + t, j)] = r[(i, j + t)];
                }
                i += 1;
            }
        }
        for j in bsn..bsn + st {
            for q in 0..nths {
                s[(j - bsn, q)] = r[(q, j)];
            }
            sdiag[i] = r[(i, j)];
            for t in 1..bsn + st - j {
                r[(i + t, j)] = r[(i, j + t)];
            }
            i += 1;
        }
    }
    Ok(Nf01bp { par, x, rx: (0..n).map(|j| rxc[j]).collect(), sdiag, s })
}
