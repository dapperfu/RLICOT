//! AB09ID: frequency-weighted B&T / SPA model reduction of unstable systems (SSS-AB09ID).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ix, ab09iy, Ab09iyGrammian, Ab09iySys, Ab09iyWeight, OrdSel, ReductionJob, Stdom};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::s::sb08::{sb08cd, sb08dd};
use crate::t::tb01::{tb01id, tb01kd, tb01pd, BalanceJob, Tb01ldJoba, Tb01pdJob};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// A weighting system `(A, B, C, D)` of [`ab09id`], overwritten on exit.
#[derive(Debug)]
pub struct Ab09idSys<'a> {
    pub a: MatMut<'a, f64>,
    pub b: MatMut<'a, f64>,
    pub c: MatMut<'a, f64>,
    pub d: MatMut<'a, f64>,
}

/// Result of [`ab09id`].
#[derive(Debug, Clone)]
pub struct Ab09idResult {
    /// Order NR of the reduced model (unstable part included).
    pub nr: usize,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// The NS frequency-weighted Hankel singular values of the stable part, decreasing.
    pub hsv: Vec<f64>,
    /// NMIN, order of the computed minimal realization of the stable part (Fortran IWORK(1)).
    pub nmin: usize,
    /// NVR, order of the left coprime factor Q of V used (Fortran IWORK(2)).
    pub nvr: usize,
    /// NWR, order of the right coprime factor Q of W used (Fortran IWORK(3)).
    pub nwr: usize,
    /// IWARN: 0, 1 (NR > NSMIN), 2 (NR cut at repeated singular values), 3 (NR < NU).
    pub iwarn: i32,
}

/// AB09ID: reduced order model `(Ar,Br,Cr,Dr)` of `(A,B,C,D)` (N states, M inputs,
/// P outputs) by the frequency-weighted square-root or balancing-free square-root
/// B&T or SPA method with left weight `v` (NV states, P inputs, PV outputs) and/or
/// right weight `w` (NW states, MW inputs, M outputs). The ALPHA-unstable part is
/// kept. On exit the leading NR parts of `a`, `b`, `c` and `d` hold the reduced
/// model; with left (right) weighting, the leading NVR (NWR) parts of `v` (`w`) hold
/// the stable coprime factor Q of the weight that was used.
///
/// Errors (`Computation { info }`): 1 ordered Schur form of A failed, 2 stable/unstable
/// separation failed, 3-5 SB08CD on V failed (info + 2), 6-8 SB08DD on W failed
/// (info + 5), 9 Grammian computation failed, 10 HSV computation failed.
///
/// Purpose: Frequency-weighted reduction for possibly unstable systems.
/// Rationale: Same sequence as the Fortran: TB01ID, TB01KD, TB01PD + SB08CD on V,
/// TB01PD + SB08DD on W, AB09IY, AB09IX with FACT = 'S'.
/// Assumptions: B and C of V and W are copied into max-size buffers for TB01PD in
/// both of the Fortran branches (P = PV or not); the arithmetic is the same.
/// Constraints: As in the Fortran, the SB08CD/SB08DD warnings (IWARN = 10+K) are
/// overwritten by AB09IX, so `iwarn` never reports them.
/// Reference: Req: SSS-AB09ID, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09id(
    dico: Dico,
    jobc: Ab09iyGrammian,
    jobo: Ab09iyGrammian,
    job: ReductionJob,
    weight: Ab09iyWeight,
    equil: Equil,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    alphac: f64,
    alphao: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    v: Ab09idSys<'_>,
    w: Ab09idSys<'_>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09idResult> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let discr = dico == Dico::Discrete;
    let fixord = ordsel == OrdSel::Fixed;
    let leftw = matches!(weight, Ab09iyWeight::Left | Ab09iyWeight::Both);
    let rightw = matches!(weight, Ab09iyWeight::Right | Ab09iyWeight::Both);
    let Ab09idSys { a: mut av, b: mut bv, c: mut cv, d: mut dv } = v;
    let Ab09idSys { a: mut aw, b: mut bw, c: mut cw, d: mut dw } = w;
    let (nv, pv, nw, mw) = (av.nrows(), cv.nrows(), aw.nrows(), bw.ncols());
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
    }
    if (discr && !(0.0..=1.0).contains(&alpha)) || (!discr && alpha > 0.0) {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if alphac.abs() > 1.0 {
        return Err(Error::IllegalArgument("ALPHAC"));
    }
    if alphao.abs() > 1.0 {
        return Err(Error::IllegalArgument("ALPHAO"));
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
    if leftw {
        if av.ncols() != nv {
            return Err(Error::IllegalArgument("AV"));
        }
        if bv.nrows() != nv || bv.ncols() != p {
            return Err(Error::IllegalArgument("BV"));
        }
        if cv.ncols() != nv {
            return Err(Error::IllegalArgument("CV"));
        }
        if dv.nrows() != pv || dv.ncols() != p {
            return Err(Error::IllegalArgument("DV"));
        }
    }
    if rightw {
        if aw.ncols() != nw {
            return Err(Error::IllegalArgument("AW"));
        }
        if bw.nrows() != nw {
            return Err(Error::IllegalArgument("BW"));
        }
        if cw.nrows() != m || cw.ncols() != nw {
            return Err(Error::IllegalArgument("CW"));
        }
        if dw.nrows() != m || dw.ncols() != mw {
            return Err(Error::IllegalArgument("DW"));
        }
    }
    if tol2 > 0.0 && !fixord && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09idResult { nr: 0, ns: 0, hsv: Vec::new(), nmin: 0, nvr: nv, nwr: nw, iwarn: 0 };
    if n.min(m).min(p) == 0 {
        return Ok(res);
    }
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }

    // Correct ALPHA to ensure stability of the retained part.
    let mut alpwrk = alpha;
    if discr {
        if alpha == 1.0 {
            alpwrk = 1.0 - EPS.sqrt();
        }
    } else if alpha == 0.0 {
        alpwrk = -EPS.sqrt();
    }

    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let nu = tb01kd(dico, Stdom::Unstable, Tb01ldJoba::General, alpwrk, a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut wr, &mut wi)
        .map_err(|e| match e {
            Error::Computation { info: 3, .. } => {
                Error::Computation { info: 2, reason: "separation of the ALPHA-stable/unstable blocks failed" }
            }
            _ => Error::Computation { info: 1, reason: "ordered real Schur form of A failed" },
        })?;
    let ns = n - nu;
    res.ns = ns;
    let mut iwarnl = 0;
    let nra = if fixord {
        if nr < nu {
            iwarnl = 3;
        }
        nr.saturating_sub(nu)
    } else {
        0
    };
    if ns == 0 {
        res.nr = nu;
        return Ok(res);
    }

    // Left weight: minimal realization, then left coprime factorization with inner denominator.
    let mut nvr = nv;
    if leftw && nv > 0 {
        let ldw = p.max(pv);
        let mut bvb = Mat::<f64>::zeros(nv, ldw);
        bvb.as_mut().subcols_mut(0, p).copy_from(bv.as_ref());
        let mut cvb = Mat::<f64>::zeros(ldw, nv);
        cvb.as_mut().subrows_mut(0, pv).copy_from(cv.as_ref());
        let nvm = tb01pd(Tb01pdJob::Minimal, Equil::Scale, p, pv, av.as_mut(), bvb.as_mut(), cvb.as_mut(), 0.0)?.nr;
        let (mut br, mut dr) = (Mat::<f64>::zeros(nvm, pv), Mat::<f64>::zeros(pv, pv));
        let out = sb08cd(
            dico, av.as_mut().submatrix_mut(0, 0, nvm, nvm), bvb.as_mut().submatrix_mut(0, 0, nvm, p),
            cvb.as_mut().submatrix_mut(0, 0, pv, nvm), dv.as_mut(), br.as_mut(), dr.as_mut(), 0.0,
        )
        .map_err(|e| match e {
            Error::Computation { info, .. } => Error::Computation { info: info + 2, reason: "coprime factorization of V failed" },
            e => e,
        })?;
        bv.as_mut().subrows_mut(0, nvm).copy_from(bvb.as_ref().submatrix(0, 0, nvm, p));
        cv.as_mut().subcols_mut(0, nvm).copy_from(cvb.as_ref().submatrix(0, 0, pv, nvm));
        nvr = out.nq;
    }

    // Right weight: minimal realization, then right coprime factorization with inner denominator.
    let mut nwr = nw;
    if rightw && nw > 0 {
        let ldw = m.max(mw);
        let mut bwb = Mat::<f64>::zeros(nw, ldw);
        bwb.as_mut().subcols_mut(0, mw).copy_from(bw.as_ref());
        let mut cwb = Mat::<f64>::zeros(ldw, nw);
        cwb.as_mut().subrows_mut(0, m).copy_from(cw.as_ref());
        nwr = tb01pd(Tb01pdJob::Minimal, Equil::Scale, mw, m, aw.as_mut(), bwb.as_mut(), cwb.as_mut(), 0.0)?.nr;
        bw.as_mut().subrows_mut(0, nwr).copy_from(bwb.as_ref().submatrix(0, 0, nwr, mw));
        cw.as_mut().subcols_mut(0, nwr).copy_from(cwb.as_ref().submatrix(0, 0, m, nwr));
    }
    if rightw && nwr > 0 {
        let (mut cr, mut dr) = (Mat::<f64>::zeros(mw, nwr), Mat::<f64>::zeros(mw, mw));
        let out = sb08dd(
            dico, aw.as_mut().submatrix_mut(0, 0, nwr, nwr), bw.as_mut().subrows_mut(0, nwr),
            cw.as_mut().subcols_mut(0, nwr), dw.as_mut(), cr.as_mut(), dr.as_mut(), 0.0,
        )
        .map_err(|e| match e {
            Error::Computation { info, .. } => Error::Computation { info: info + 5, reason: "coprime factorization of W failed" },
            e => e,
        })?;
        nwr = out.nq;
    }
    res.nvr = nvr;
    res.nwr = nwr;

    // Cholesky factors S and R of the weighted Grammians of the stable part.
    let mut a2 = a.as_mut().submatrix_mut(nu, nu, ns, ns);
    let mut b2 = b.as_mut().subrows_mut(nu, ns);
    let mut c2 = c.as_mut().subcols_mut(nu, ns);
    let (mut s, mut r) = (Mat::<f64>::zeros(ns, ns), Mat::<f64>::zeros(ns, ns));
    let vsys = if leftw {
        Ab09iySys { a: av.as_ref().submatrix(0, 0, nvr, nvr), b: bv.as_ref().subrows(0, nvr), c: cv.as_ref().subcols(0, nvr), d: dv.as_ref() }
    } else {
        Ab09iySys { a: av.as_ref(), b: bv.as_ref(), c: cv.as_ref(), d: dv.as_ref() }
    };
    let wsys = if rightw {
        Ab09iySys { a: aw.as_ref().submatrix(0, 0, nwr, nwr), b: bw.as_ref().subrows(0, nwr), c: cw.as_ref().subcols(0, nwr), d: dw.as_ref() }
    } else {
        Ab09iySys { a: aw.as_ref(), b: bw.as_ref(), c: cw.as_ref(), d: dw.as_ref() }
    };
    let iy = ab09iy(dico, jobc, jobo, weight, alphac, alphao, a2.as_ref(), b2.as_ref(), c2.as_ref(), vsys, wsys, s.as_mut(), r.as_mut())
        .map_err(|_| Error::Computation { info: 9, reason: "computation of the weighted Grammians failed" })?;

    let ix = ab09ix(
        dico, job, true, ordsel, nra, iy.scalec, iy.scaleo, a2.as_mut(), b2.as_mut(), c2.as_mut(), d.as_mut(),
        s.as_mut(), r.as_mut(), tol1, tol2,
    )
    .map_err(|_| Error::Computation { info: 10, reason: "computation of Hankel singular values failed" })?;
    res.iwarn = ix.iwarn.max(iwarnl);
    res.nmin = ix.nminr;
    res.hsv = ix.hsv;
    res.nr = ix.nr + nu;
    Ok(res)
}
