//! TG01HD: orthogonal reduction of a descriptor system to controllability staircase form (SSS-TG01HD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::t::tg01::{tg01hx, Accumulate};
use faer::MatMut;

/// Which controllability form [`tg01hd`] computes (Fortran JOBCON).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobCon {
    /// 'C': separate both finite and infinite uncontrollable eigenvalues.
    Complete,
    /// 'F': separate only the finite uncontrollable eigenvalues.
    Finite,
    /// 'I': separate only the nonzero infinite uncontrollable eigenvalues.
    Infinite,
}

/// Result of [`tg01hd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tg01hd {
    /// NCONT: order of the reduced (controllable) descriptor system.
    pub ncont: usize,
    /// NIUCON: number of uncontrollable infinite eigenvalues (0 unless Complete).
    pub niucon: usize,
    /// NRBLCK: number of full row rank blocks in the staircase form.
    pub nrblck: usize,
    /// RTAU(1..NRBLCK): row dimensions of the staircase blocks.
    pub rtau: Vec<usize>,
}

/// TG01HD: for N x N `a`, `e`, N x M `b`, P x N `c`, compute orthogonal Q, Z
/// with `(Q'AZ - lambda Q'EZ, Q'B, CZ)` in controllability staircase form,
/// the leading NCONT part being controllable (finite, infinite or both by
/// `jobcon`). `q`, `z` (N x N) are accumulated by `compq`, `compz`; with
/// [`Accumulate::No`] they may be `None`. `tol < 1` (`<= 0`: `N*N*EPS`).
///
/// Purpose: Controllable-part separation for descriptor systems.
/// Rationale: two TG01HX passes (on A-lambda E, then on E-lambda A), as in the Fortran.
/// Reference: Req: SSS-TG01HD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tg01hd(
    jobcon: JobCon,
    compq: Accumulate,
    compz: Accumulate,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    mut z: Option<MatMut<'_, f64>>,
    tol: f64,
) -> Result<Tg01hd> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let fincon = jobcon != JobCon::Infinite;
    let infcon = jobcon != JobCon::Finite;
    let (mut jobq, mut jobz) = (compq, compz);
    let (nr, lba, mut nrblck, mut rtau);
    if fincon {
        let r = tg01hx(
            jobq, jobz, n, n.saturating_sub(1), a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(),
            q.as_mut().map(|x| x.as_mut()), z.as_mut().map(|x| x.as_mut()), tol,
        )?;
        lba = match r.nrblck {
            0 => 0,
            1 => r.rtau[0] - 1,
            _ => r.rtau[0] + r.rtau[1] - 1,
        };
        nr = r.nr;
        nrblck = r.nrblck;
        rtau = r.rtau;
        if jobq != Accumulate::No {
            jobq = Accumulate::Update;
        }
        if jobz != Accumulate::No {
            jobz = Accumulate::Update;
        }
    } else {
        nr = n;
        lba = n.saturating_sub(1);
        nrblck = 0;
        rtau = Vec::new();
    }
    let (ncont, niucon);
    if infcon {
        let r = tg01hx(jobq, jobz, nr, lba, e, a, b, c, q, z, tol)?;
        ncont = r.nr;
        niucon = if fincon { nr - ncont } else { 0 };
        nrblck = r.nrblck;
        rtau = r.rtau;
    } else {
        ncont = nr;
        niucon = 0;
    }
    Ok(Tg01hd { ncont, niucon, nrblck, rtau })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn similarity_holds() {
        let a0 = mat![[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 3.0]];
        let e0 = mat![[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]];
        let b0 = mat![[1.0], [0.0], [0.0]];
        let c0 = mat![[1.0, 1.0, 1.0]];
        let (mut a, mut e, mut b, mut c) = (a0.clone(), e0.clone(), b0.clone(), c0.clone());
        let mut q = Mat::<f64>::zeros(3, 3);
        let mut z = Mat::<f64>::zeros(3, 3);
        let r = tg01hd(
            JobCon::Complete, Accumulate::Init, Accumulate::Init,
            a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), Some(q.as_mut()), Some(z.as_mut()), 0.0,
        )
        .unwrap();
        assert!(r.ncont <= 3);
        assert!((q.transpose() * &a0 * &z - &a).norm_max() < 1e-12);
        assert!((q.transpose() * &e0 * &z - &e).norm_max() < 1e-12);
        assert!((q.transpose() * &b0 - &b).norm_max() < 1e-12);
        assert!((&c0 * &z - &c).norm_max() < 1e-12);
        assert!(tg01hd(
            JobCon::Finite, Accumulate::No, Accumulate::No,
            a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), None, None, 1.0,
        )
        .is_err());
    }
}
