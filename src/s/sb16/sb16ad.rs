//! SB16AD: frequency-weighted controller reduction for the ALPHA-stable part (SSS-SB16AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ix, OrdSel, ReductionJob, Stdom};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::s::sb16::{sb16ay, Sb16ayGrammian, Sb16ayWeight};
use crate::t::tb01::{tb01id, tb01kd, BalanceJob, Tb01ldJoba};
use crate::types::Dico;
use faer::{Mat, MatMut, MatRef};

/// Result of [`sb16ad`].
#[derive(Debug, Clone)]
pub struct Sb16adResult {
    /// NCR: order of the reduced controller (unstable part included).
    pub ncr: usize,
    /// NCS: dimension of the ALPHA-stable part of the controller.
    pub ncs: usize,
    /// NCMIN (Fortran IWORK(1)): order of the minimal realization of the stable part.
    pub ncmin: usize,
    /// HSVC: frequency-weighted Hankel singular values of the stable part (length NCS, decreasing).
    pub hsvc: Vec<f64>,
    /// IWARN: 0, 1 (NCR > minimal order), 2 (repeated singular values), 3 (NCR < NCU).
    pub iwarn: i32,
}

/// SB16AD: reduced order controller `(Acr, Bcr, Ccr, Dcr)` of the controller
/// `K = (ac, bc, cc, dc)` (`ac` NC-by-NC, `bc` NC-by-P, `cc` M-by-NC, `dc`
/// M-by-P, overwritten) of the plant `G = (a, b, c, d)` (`a` N-by-N, `b`
/// N-by-M, `c` P-by-N, `d` P-by-M), by frequency-weighted B&T or SPA
/// reduction of the ALPHA-stable part of K; the ALPHA-unstable part (order
/// NCU) is kept. `equil` scales both triplets first (then `a`, `b`, `c` are
/// returned scaled). `ncr` is the desired order for `OrdSel::Fixed`.
///
/// Errors (`Computation { info }`): 1-5 as in [`sb16ay`] (closed loop not
/// well-posed, Schur form failed, not stable, eigenproblem failed, Ac2 not
/// stable), 5 ordered Schur form of Ac failed, 6 block separation failed,
/// 7 Hankel singular value computation failed.
///
/// Purpose: Port of SLICOT SB16AD.
/// Rationale: Same steps as the Fortran: TB01ID on both triplets, TB01KD
/// ('Unstable') on Ac, SB16AY Grammian factors, AB09IX ('Schur') on Ac2.
/// Assumptions: alpha <= 0 (continuous) or 0 <= alpha <= 1 (discrete).
/// Constraints: no workspace arguments; as in the Fortran, SB16AY's INFO 5
/// and the TB01KD Schur failure share the code 5.
/// Reference: Req: SSS-SB16AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb16ad(
    dico: Dico,
    jobc: Sb16ayGrammian,
    jobo: Sb16ayGrammian,
    jobmr: ReductionJob,
    weight: Sb16ayWeight,
    equil: bool,
    ordsel: OrdSel,
    ncr: usize,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    mut ac: MatMut<'_, f64>,
    mut bc: MatMut<'_, f64>,
    mut cc: MatMut<'_, f64>,
    mut dc: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Sb16adResult> {
    let discr = dico == Dico::Discrete;
    let fixord = ordsel == OrdSel::Fixed;
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let nc = ac.nrows();
    if fixord && ncr > nc {
        return Err(Error::IllegalArgument("NCR"));
    }
    if (discr && !(0.0..=1.0).contains(&alpha)) || (!discr && alpha > 0.0) {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if ac.ncols() != nc {
        return Err(Error::IllegalArgument("AC"));
    }
    if bc.nrows() != nc || bc.ncols() != p {
        return Err(Error::IllegalArgument("BC"));
    }
    if cc.nrows() != m || cc.ncols() != nc {
        return Err(Error::IllegalArgument("CC"));
    }
    if dc.nrows() != m || dc.ncols() != p {
        return Err(Error::IllegalArgument("DC"));
    }
    if tol2 > 0.0 && !fixord && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Sb16adResult { ncr: 0, ncs: 0, ncmin: 0, hsvc: Vec::new(), iwarn: 0 };
    if nc.min(m).min(p) == 0 {
        return Ok(res);
    }
    if equil {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
        tb01id(BalanceJob::All, 100.0, ac.as_mut(), bc.as_mut(), cc.as_mut())?;
    }
    let mut alpwrk = alpha;
    if discr {
        if alpha == 1.0 {
            alpwrk = 1.0 - EPS.sqrt();
        }
    } else if alpha == 0.0 {
        alpwrk = -EPS.sqrt();
    }
    let mut u = Mat::<f64>::zeros(nc, nc);
    let (mut wr, mut wi) = (vec![0.0; nc], vec![0.0; nc]);
    let ncu = tb01kd(dico, Stdom::Unstable, Tb01ldJoba::General, alpwrk, ac.as_mut(), bc.as_mut(), cc.as_mut(), u.as_mut(), &mut wr, &mut wi).map_err(|e| match e {
        Error::Computation { info: 3, .. } => Error::Computation { info: 6, reason: "the separation of the ALPHA-stable/unstable diagonal blocks failed" },
        Error::Computation { .. } => Error::Computation { info: 5, reason: "the computation of the ordered real Schur form of Ac failed" },
        e => e,
    })?;
    let ncs = nc - ncu;
    res.ncs = ncs;
    let (nra, iwarnl) = if fixord { (ncr.saturating_sub(ncu), if ncr < ncu { 3 } else { 0 }) } else { (0, 0) };
    if ncs == 0 {
        res.ncr = ncu;
        return Ok(res);
    }

    // Cholesky factors S (TI) and R (T) of the weighted Grammians of Ac2.
    let mut ti = Mat::<f64>::zeros(ncs, ncs);
    let mut t = Mat::<f64>::zeros(ncs, ncs);
    let sc = sb16ay(dico, jobc, jobo, weight, ncs, a.as_ref(), b.as_ref(), c.as_ref(), d, ac.as_ref(), bc.as_ref(), cc.as_ref(), dc.as_ref(), ti.as_mut(), t.as_mut())?;

    let r = ab09ix(
        dico,
        jobmr,
        true,
        ordsel,
        nra,
        sc.scalec,
        sc.scaleo,
        ac.as_mut().submatrix_mut(ncu, ncu, ncs, ncs),
        bc.as_mut().submatrix_mut(ncu, 0, ncs, p),
        cc.as_mut().submatrix_mut(0, ncu, m, ncs),
        dc.as_mut(),
        ti.as_mut(),
        t.as_mut(),
        tol1,
        tol2,
    )
    .map_err(|e| match e {
        Error::Computation { .. } => Error::Computation { info: 7, reason: "the computation of Hankel singular values failed" },
        e => e,
    })?;
    res.iwarn = r.iwarn.max(iwarnl);
    res.ncr = r.nr + ncu;
    res.ncmin = r.nminr;
    res.hsvc = r.hsv;
    Ok(res)
}
