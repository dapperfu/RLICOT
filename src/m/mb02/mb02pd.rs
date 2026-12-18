//! MB02PD: solve op(A) X = B by LU with equilibration, refinement and error bounds (SSS-MB02PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlacpy, EPS, SAFE_MIN};
use crate::la::dgecon::dgecon;
use crate::la::dgeequ::dgeequ;
use crate::la::dgerfs::dgerfs;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlantr::dlantr;
pub use crate::la::dlaqge::Equed;
use crate::la::dlaqge::dlaqge;
use crate::types::{Diag, Part, Trans, Uplo};
use faer::{Mat, MatMut};

/// Whether A is supplied factored (Fortran FACT = 'F', 'N', 'E').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fact {
    /// `af`, `ipiv` (and `equed`, `r`, `c`) hold the factored form on entry.
    Factored,
    /// A is copied to `af` and factored.
    NotFactored,
    /// A is equilibrated if necessary, then copied to `af` and factored.
    Equilibrate,
}

/// Result of MB02PD.
#[derive(Debug, Clone)]
pub struct Mb02pdResult {
    /// Solution X of the original system.
    pub x: Mat<f64>,
    /// Reciprocal condition estimate of (equilibrated) A; `None` for `Fact::Factored`.
    pub rcond: Option<f64>,
    /// Forward error bound per column of X.
    pub ferr: Vec<f64>,
    /// Componentwise backward error per column of X.
    pub berr: Vec<f64>,
    /// Reciprocal pivot growth factor; `None` for `Fact::Factored`.
    pub rpvgrw: Option<f64>,
    /// Fortran INFO = N+1: RCOND < EPS, A is singular to working precision,
    /// but X, FERR and BERR were still computed.
    pub ill_conditioned: bool,
}

/// Purpose: Solve `op(A) X = B` for n-by-n `a` with the LU factorization,
/// optional equilibration, iterative refinement and error bounds (LAPACK DGESVX scheme).
/// Rationale: `ipiv` is 0-based; `equed`, `r`, `c` are inputs for
/// `Fact::Factored` and outputs otherwise, as are `af` and `ipiv`. `a` and `b`
/// are overwritten by their equilibrated forms when `equed` is not `None`.
/// Constraints: An exactly zero U(i,i) gives `Error::Computation { info: i }`.
/// Reference: Req: SSS-MB02PD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02pd(
    fact: Fact,
    trans: Trans,
    mut a: MatMut<'_, f64>,
    mut af: MatMut<'_, f64>,
    ipiv: &mut [usize],
    equed: &mut Equed,
    r: &mut [f64],
    c: &mut [f64],
    mut b: MatMut<'_, f64>,
) -> Result<Mb02pdResult> {
    let n = a.nrows();
    let nrhs = b.ncols();
    let notran = trans == Trans::No;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if af.nrows() != n || af.ncols() != n {
        return Err(Error::IllegalArgument("AF"));
    }
    if ipiv.len() != n || (fact == Fact::Factored && ipiv.iter().any(|&p| p >= n)) {
        return Err(Error::IllegalArgument("IPIV"));
    }
    if r.len() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if c.len() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let smlnum = SAFE_MIN;
    let bignum = 1.0 / smlnum;
    let (mut rowcnd, mut colcnd) = (1.0, 1.0);
    if fact != Fact::Factored {
        *equed = Equed::None;
    } else {
        let cnd = |v: &[f64]| {
            let mn = v.iter().cloned().fold(bignum, f64::min);
            let mx = v.iter().cloned().fold(0.0, f64::max);
            (mn, if n > 0 { mn.max(smlnum) / mx.min(bignum) } else { 1.0 })
        };
        if equed.rows() {
            let (mn, cd) = cnd(r);
            if mn <= 0.0 {
                return Err(Error::IllegalArgument("R"));
            }
            rowcnd = cd;
        }
        if equed.cols() {
            let (mn, cd) = cnd(c);
            if mn <= 0.0 {
                return Err(Error::IllegalArgument("C"));
            }
            colcnd = cd;
        }
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if fact == Fact::Equilibrate {
        if let Ok(e) = dgeequ(a.as_ref()) {
            r.copy_from_slice(&e.r);
            c.copy_from_slice(&e.c);
            rowcnd = e.rowcnd;
            colcnd = e.colcnd;
            *equed = dlaqge(a.as_mut(), r, c, rowcnd, colcnd, e.amax);
        }
    }
    let scale_rows = |b: &mut MatMut<'_, f64>, s: &[f64]| {
        for j in 0..b.ncols() {
            for i in 0..n {
                b[(i, j)] *= s[i];
            }
        }
    };
    if notran {
        if equed.rows() {
            scale_rows(&mut b, r);
        }
    } else if equed.cols() {
        scale_rows(&mut b, c);
    }
    let mut out = Mb02pdResult {
        x: Mat::zeros(n, nrhs),
        rcond: None,
        ferr: vec![0.0; nrhs],
        berr: vec![0.0; nrhs],
        rpvgrw: None,
        ill_conditioned: false,
    };
    if fact != Fact::Factored {
        dlacpy(Part::Full, a.as_ref(), af.as_mut());
        let (p, info) = dgetrf(af.as_mut());
        ipiv.copy_from_slice(&p);
        if let Some(i) = info {
            return Err(Error::Computation { info: i as i32, reason: "U(i,i) is exactly zero; A is singular" });
        }
        let norm = if notran { Norm::One } else { Norm::Inf };
        let anorm = dlange(norm, a.as_ref());
        let g = dlantr(Norm::Max, Uplo::Upper, Diag::NonUnit, af.as_ref());
        out.rpvgrw = Some(if g == 0.0 { 1.0 } else { dlange(Norm::Max, a.as_ref()) / g });
        let rcond = dgecon(norm, af.as_ref(), anorm);
        out.rcond = Some(rcond);
        out.ill_conditioned = rcond < EPS;
    }
    if n == 0 || nrhs == 0 {
        return Ok(out);
    }
    dlacpy(Part::Full, b.as_ref(), out.x.as_mut());
    dgetrs(trans, af.as_ref(), ipiv, out.x.as_mut());
    let (ferr, berr) = dgerfs(trans, a.as_ref(), af.as_ref(), ipiv, b.as_ref(), out.x.as_mut());
    out.ferr = ferr;
    out.berr = berr;
    if notran {
        if equed.cols() {
            scale_rows(&mut out.x.as_mut(), c);
            out.ferr.iter_mut().for_each(|f| *f /= colcnd);
        }
    } else if equed.rows() {
        scale_rows(&mut out.x.as_mut(), r);
        out.ferr.iter_mut().for_each(|f| *f /= rowcnd);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn equilibrated_and_refactored_solves() {
        let a0 = mat![[1e6, 2.0, 0.0], [1.0, 3e-3, 1.0], [0.0, 4.0, 5.0]];
        let xt = mat![[1.0, -1.0], [2.0, 0.5], [3.0, 2.0]];
        for trans in [Trans::No, Trans::Yes] {
            let op = if trans == Trans::No { a0.clone() } else { a0.transpose().to_owned() };
            let b0: Mat<f64> = &op * &xt;
            let (mut a, mut b) = (a0.clone(), b0.clone());
            let mut af = Mat::<f64>::zeros(3, 3);
            let mut ipiv = [0; 3];
            let mut eq = Equed::None;
            let (mut r, mut c) = ([0.0; 3], [0.0; 3]);
            let res = mb02pd(Fact::Equilibrate, trans, a.as_mut(), af.as_mut(), &mut ipiv, &mut eq, &mut r, &mut c, b.as_mut()).unwrap();
            assert!((&res.x - &xt).norm_max() < 1e-10);
            assert!(!res.ill_conditioned && res.rcond.unwrap() > 0.0);
            // Reuse the factors with the scaled A and the original B.
            let mut b2 = b0.clone();
            let res2 = mb02pd(Fact::Factored, trans, a.as_mut(), af.as_mut(), &mut ipiv, &mut eq, &mut r, &mut c, b2.as_mut()).unwrap();
            assert!((&res2.x - &xt).norm_max() < 1e-10);
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        let mut af = Mat::<f64>::zeros(2, 2);
        let r = mb02pd(Fact::NotFactored, Trans::No, s.as_mut(), af.as_mut(), &mut [0; 2], &mut Equed::None, &mut [0.0; 2], &mut [0.0; 2], Mat::<f64>::zeros(2, 1).as_mut());
        assert!(matches!(r, Err(Error::Computation { info: 2, .. })));
    }
}
