//! TB01PD: minimal, controllable or observable block Hessenberg realization (SSS-TB01PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb01id::{tb01id, BalanceJob};
use super::tb01ud::tb01ud;
use super::tb01xd::{tb01xd, JobD};
use super::tb01zd::JobZ;
use crate::a::ab07::ab07md;
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use faer::{Mat, MatMut};

/// Which parts TB01PD removes (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tb01pdJob {
    /// 'M': uncontrollable and unobservable parts (minimal realization).
    Minimal,
    /// 'C': uncontrollable part only.
    Controllable,
    /// 'O': unobservable part only.
    Observable,
}

/// Result of [`tb01pd`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tb01pd {
    /// Order of the reduced realization.
    pub nr: usize,
    /// Fortran IWORK(1:N): orders of the diagonal blocks of the staircase
    /// form of the reduced A, followed by zeros.
    pub blocks: Vec<usize>,
}

/// Purpose: Port of SLICOT TB01PD. Reduce `(A, B, C)` to a minimal,
/// controllable or observable realization `(Ar, Br, Cr)` held in the leading
/// `nr x nr`, `nr x m`, `p x nr` parts of `a`, `b`, `c`.
/// Rationale: Same steps as the Fortran: optional TB01ID, TB01UD on the system,
/// TB01UD on the dual (AB07MD) and TB01XD to transpose back.
/// Assumptions: `a` is `n x n`, `b` is `n x max(m,p)` (B in the first `m` columns),
/// `c` is `max(m,p) x n` (C in the first `p` rows), as the Fortran storage of B and C.
/// Constraints: `tol <= 0` uses the TB01UD default `n*n*eps`.
/// Reference: Req: SSS-TB01PD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb01pd(
    job: Tb01pdJob,
    equil: Equil,
    m: usize,
    p: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Tb01pd> {
    let n = a.nrows();
    let mx = m.max(p);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || (n > 0 && b.ncols() < mx) {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n || (n > 0 && c.nrows() < mx) {
        return Err(Error::IllegalArgument("C"));
    }
    let lnjobc = job != Tb01pdJob::Controllable;
    let lnjobo = job != Tb01pdJob::Observable;
    if n == 0 || (lnjobc && n.min(p) == 0) || (lnjobo && n.min(m) == 0) {
        return Ok(Tb01pd { nr: 0, blocks: vec![0; n] });
    }
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 0.0, a.as_mut(), b.as_mut().subcols_mut(0, m), c.as_mut().subrows_mut(0, p))?;
    }
    let mut blocks = vec![0usize; n];
    let mut indcon = 0;
    let ncont = if lnjobo {
        let r = tb01ud(JobZ::None, a.as_mut(), b.as_mut().subcols_mut(0, m), c.as_mut().subrows_mut(0, p), tol)?;
        indcon = r.indcon;
        blocks[..r.nblk.len()].copy_from_slice(&r.nblk);
        r.ncont
    } else {
        n
    };
    let nr = if lnjobc {
        let dual = ab07md(
            a.as_mut().submatrix_mut(0, 0, ncont, ncont),
            b.as_ref().submatrix(0, 0, ncont, m),
            c.as_ref().submatrix(0, 0, p, ncont),
            None,
        )?;
        b.as_mut().submatrix_mut(0, 0, ncont, p).copy_from(&dual.b);
        c.as_mut().submatrix_mut(0, 0, m, ncont).copy_from(&dual.c);
        let r = tb01ud(
            JobZ::None,
            a.as_mut().submatrix_mut(0, 0, ncont, ncont),
            b.as_mut().submatrix_mut(0, 0, ncont, p),
            c.as_mut().submatrix_mut(0, 0, m, ncont),
            tol,
        )?;
        indcon = r.indcon;
        blocks[..r.nblk.len()].copy_from_slice(&r.nblk);
        let nr = r.ncont;
        let kl = if indcon > 0 { blocks[0] - 1 + if indcon >= 2 { blocks[1] } else { 0 } } else { 0 };
        let mut d = Mat::<f64>::zeros(0, 0);
        tb01xd(
            JobD::ZeroD,
            p,
            m,
            kl,
            nr.saturating_sub(1),
            a.as_mut().submatrix_mut(0, 0, nr, nr),
            b.as_mut().submatrix_mut(0, 0, nr, mx),
            c.as_mut().submatrix_mut(0, 0, mx, nr),
            d.as_mut(),
        )?;
        nr
    } else {
        ncont
    };
    for x in blocks.iter_mut().skip(indcon) {
        *x = 0;
    }
    Ok(Tb01pd { nr, blocks })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_unobservable_mode() {
        // x1 observable and controllable, x2 controllable but not observable.
        let mut a = faer::mat![[-1.0, 0.0], [0.0, -2.0]];
        let mut b = faer::mat![[1.0], [1.0]];
        let mut c = faer::mat![[1.0, 0.0]];
        let r = tb01pd(Tb01pdJob::Minimal, Equil::NoScale, 1, 1, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
        assert_eq!(r.nr, 1);
        assert!((a[(0, 0)] + 1.0).abs() < 1e-12);
        assert!((b[(0, 0)] * c[(0, 0)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bad_c() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 2);
        let mut c = Mat::<f64>::zeros(1, 2);
        let r = tb01pd(Tb01pdJob::Minimal, Equil::NoScale, 1, 2, a.as_mut(), b.as_mut(), c.as_mut(), 0.0);
        assert_eq!(r, Err(Error::IllegalArgument("C")));
    }
}
