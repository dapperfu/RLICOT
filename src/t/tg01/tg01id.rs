//! TG01ID: orthogonal reduction of a descriptor system to observability staircase form (SSS-TG01ID).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab07::ab07md;
use crate::error::{Error, Result};
use crate::m::ma02::{ma02bd, ma02cd};
use crate::t::tb01::{tb01xd, JobD};
use crate::t::tg01::{tg01hx, Accumulate};
use crate::types::Side;
use faer::{Mat, MatMut};

/// Which observability form [`tg01id`] computes (Fortran JOBOBS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobObs {
    /// 'O': separate both finite and infinite unobservable eigenvalues.
    Complete,
    /// 'F': separate only the finite unobservable eigenvalues.
    Finite,
    /// 'I': separate only the nonzero infinite unobservable eigenvalues.
    Infinite,
}

/// Result of [`tg01id`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tg01id {
    /// NOBSV: order of the reduced (observable) descriptor system.
    pub nobsv: usize,
    /// NIUOBS: number of unobservable infinite eigenvalues (0 unless Complete).
    pub niuobs: usize,
    /// NLBLCK: number of full column rank blocks in the staircase form.
    pub nlblck: usize,
    /// CTAU(1..NLBLCK): column dimensions of the staircase blocks.
    pub ctau: Vec<usize>,
}

fn band(nblck: usize, tau: &[usize]) -> usize {
    match nblck {
        0 => 0,
        1 => tau[0] - 1,
        _ => tau[0] + tau[1] - 1,
    }
}

/// TG01ID: for N x N `a`, `e`, N x M `b`, P x N `c`, compute orthogonal Q, Z
/// with `(Q'AZ - lambda Q'EZ, Q'B, CZ)` in observability staircase form,
/// the trailing NOBSV part being observable (finite, infinite or both by
/// `jobobs`). `q`, `z` (N x N) are accumulated by `compq`, `compz`; with
/// [`Accumulate::No`] they may be `None`. `tol < 1` (`<= 0`: `N*N*EPS`).
///
/// Purpose: Observable-part separation for descriptor systems.
/// Rationale: TG01HX on the dual system, then pertransposition back, as in the Fortran.
/// Reference: Req: SSS-TG01ID, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tg01id(
    jobobs: JobObs,
    compq: Accumulate,
    compz: Accumulate,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    mut z: Option<MatMut<'_, f64>>,
    tol: f64,
) -> Result<Tg01id> {
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if m > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let finobs = jobobs != JobObs::Infinite;
    let infobs = jobobs != JobObs::Finite;
    let (mut jobq, mut jobz) = (compq, compz);
    let bin = if m > 0 { b.as_ref().to_owned() } else { Mat::zeros(n, 0) };
    let dual = ab07md(a.as_mut(), bin.as_ref(), c.as_ref(), None)?;
    let (mut bd, mut cd) = (dual.b, dual.c);
    for i in 1..n {
        for j in 0..i {
            let t = e[(i, j)];
            e[(i, j)] = e[(j, i)];
            e[(j, i)] = t;
        }
    }
    let nm1 = n.saturating_sub(1);
    let (nr, mut lba, mut lbe, mut nlblck, mut ctau);
    if finobs {
        let r = tg01hx(
            jobz, jobq, n, nm1, a.as_mut(), e.as_mut(), bd.as_mut(), cd.as_mut(),
            z.as_mut().map(|x| x.as_mut()), q.as_mut().map(|x| x.as_mut()), tol,
        )?;
        lba = band(r.nrblck, &r.rtau);
        nr = r.nr;
        nlblck = r.nrblck;
        ctau = r.rtau;
        if jobq != Accumulate::No {
            jobq = Accumulate::Update;
        }
        if jobz != Accumulate::No {
            jobz = Accumulate::Update;
        }
        lbe = 0;
    } else {
        nr = n;
        lba = nm1;
        lbe = lba;
        nlblck = 0;
        ctau = Vec::new();
    }
    let (nobsv, niuobs);
    if infobs {
        let r = tg01hx(
            jobz, jobq, nr, lba, e.as_mut(), a.as_mut(), bd.as_mut(), cd.as_mut(),
            z.as_mut().map(|x| x.as_mut()), q.as_mut().map(|x| x.as_mut()), tol,
        )?;
        nobsv = r.nr;
        niuobs = if finobs { nr - nobsv } else { 0 };
        lbe = band(r.nrblck, &r.rtau);
        nlblck = r.nrblck;
        ctau = r.rtau;
        lba = 0;
    } else {
        nobsv = nr;
        niuobs = 0;
    }
    // Pertransposed dual, exploiting the band structure of A and E.
    let lba = (lba as isize).max(niuobs as isize - 1).max(n as isize - nobsv as isize - niuobs as isize - 1);
    let lba = (lba.max(0) as usize).min(nm1);
    if p == 0 || nr == 0 {
        lbe = nm1;
    }
    let mx = m.max(p);
    let mut bw = Mat::<f64>::zeros(n, mx);
    bw.as_mut().subcols_mut(0, p).copy_from(&bd);
    let mut cw = Mat::<f64>::zeros(mx, n);
    cw.as_mut().subrows_mut(0, m).copy_from(&cd);
    let mut dum = Mat::<f64>::zeros(0, 0);
    tb01xd(JobD::ZeroD, p, m, lba, nm1, a.as_mut(), bw.as_mut(), cw.as_mut(), dum.as_mut())?;
    if m > 0 {
        b.copy_from(bw.as_ref().subcols(0, m));
    }
    c.copy_from(cw.as_ref().subrows(0, p));
    ma02cd(lbe, nm1, e.as_mut())?;
    if compz != Accumulate::No {
        if let Some(z) = z.as_mut() {
            ma02bd(Side::Right, z.as_mut());
        }
    }
    if compq != Accumulate::No {
        if let Some(q) = q.as_mut() {
            ma02bd(Side::Right, q.as_mut());
        }
    }
    Ok(Tg01id { nobsv, niuobs, nlblck, ctau })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn similarity_holds() {
        let a0 = mat![[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 3.0]];
        let e0 = mat![[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]];
        let b0 = mat![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let c0 = mat![[1.0, 0.0, 0.0]];
        let (mut a, mut e, mut b, mut c) = (a0.clone(), e0.clone(), b0.clone(), c0.clone());
        let mut q = Mat::<f64>::zeros(3, 3);
        let mut z = Mat::<f64>::zeros(3, 3);
        let r = tg01id(
            JobObs::Complete, Accumulate::Init, Accumulate::Init,
            a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), Some(q.as_mut()), Some(z.as_mut()), 0.0,
        )
        .unwrap();
        assert!(r.nobsv <= 3);
        assert!((q.transpose() * &a0 * &z - &a).norm_max() < 1e-12);
        assert!((q.transpose() * &e0 * &z - &e).norm_max() < 1e-12);
        assert!((q.transpose() * &b0 - &b).norm_max() < 1e-12);
        assert!((&c0 * &z - &c).norm_max() < 1e-12);
        assert!(tg01id(
            JobObs::Finite, Accumulate::No, Accumulate::No,
            a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), None, None, 1.0,
        )
        .is_err());
    }
}
