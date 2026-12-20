//! AB09JD: frequency-weighted optimal Hankel-norm approximation with op(V), op(W)
//! weights (SSS-AB09JD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab07::ab07nd;
use crate::a::ab08::ab08md;
use crate::a::ab09::ab09kd::{alpha_work, check_weight, remap, sep_err};
use crate::a::ab09::{ab09cx, ab09jv, ab09jw, Ab09idSys, Ab09kdResult, EvForm, KxJob, OrdSel, ProjJob, Stdom};
use crate::a::ag07::ag07bd;
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::t::tb01::{tb01id, tb01kd, BalanceJob, Tb01ldJoba};
use crate::types::Dico;
use faer::{Mat, MatMut, MatRef};

/// Weighting operator op(X) of [`ab09jd`] (Fortran JOBV / JOBW).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09jdWeightOp {
    /// 'N': X = I (no weighting).
    None,
    /// 'V' (JOBV) / 'W' (JOBW): op(X) = X.
    Direct,
    /// 'I': op(X) = inv(X).
    Inverse,
    /// 'C': op(X) = conj(X).
    Conj,
    /// 'R': op(X) = conj(inv(X)).
    ConjInverse,
}

/// Computational approach of [`ab09jd`] (Fortran JOBINV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09jdJobInv {
    /// 'N': inverse free descriptor system approach.
    Descriptor,
    /// 'I': inversion based standard approach.
    Inversion,
    /// 'A': inversion, switching to the descriptor approach for ill-conditioned DV/DW.
    Auto,
}

/// INFO codes of one weighting side: (descriptor QZ, descriptor Sylvester,
/// explicit-inverse Schur, explicit-inverse Sylvester, direct Schur, direct
/// Sylvester, not antistable, not invertible).
struct Codes([i32; 8]);
const LEFT: Codes = Codes([5, 16, 10, 14, 3, 12, 18, 20]);
const RIGHT: Codes = Codes([6, 17, 11, 15, 4, 13, 19, 21]);

/// Which realization of the weight a projection uses.
enum Op {
    Direct,
    Explicit([Mat<f64>; 4]),
    Descriptor([Mat<f64>; 5]),
}

/// Purpose: Choose the realization of inv(X) as the Fortran does: an explicit
/// AB07ND inverse unless JOBINV = 'N', or the inverse is singular/ill-conditioned
/// (RCOND <= 1e-4 for 'A', <= sqrt(eps) otherwise), in which case the AG07BD
/// descriptor inverse of order NX + K is used.
/// Reference: plans/20261218_173616_complete-slicot-port.md
fn inverse(x: &Ab09idSys<'_>, jobinv: Ab09jdJobInv, codes: &Codes) -> Result<Op> {
    let nx = x.a.nrows();
    if jobinv != Ab09jdJobInv::Descriptor {
        let (mut a, mut b, mut c, mut d) = (x.a.to_owned(), x.b.to_owned(), x.c.to_owned(), x.d.to_owned());
        let thr = if jobinv == Ab09jdJobInv::Auto { 1e-4 } else { EPS.sqrt() };
        let ok = match ab07nd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()) {
            Ok((rcond, warn)) => !warn && rcond > thr,
            Err(Error::Computation { .. }) => false,
            Err(e) => return Err(e),
        };
        if ok {
            return Ok(Op::Explicit([a, b, c, d]));
        }
        if nx == 0 {
            return Err(Error::Computation { info: codes.0[7], reason: "the weight is not invertible" });
        }
    }
    let s = ag07bd(x.a.as_ref(), None, x.b.as_ref(), x.c.as_ref(), x.d.as_ref())?;
    Ok(Op::Descriptor([s.ai, s.ei, s.bi, s.ci, s.di]))
}

fn map(e: Error, op: &Op, codes: &Codes) -> Error {
    let c = &codes.0;
    remap(e, |i| match (op, i) {
        (_, 4) => c[6],
        (Op::Descriptor(_), 1) => c[0],
        (Op::Descriptor(_), 2) => c[1],
        (Op::Explicit(_), 1) => c[2],
        (Op::Explicit(_), 3) => c[3],
        (Op::Direct, 1) => c[4],
        (Op::Direct, 3) => c[5],
        (_, i) => i,
    })
}

/// Left projection: C, D <- CS, DS of the stable projection of op(V)*G (AB09JV).
#[allow(clippy::too_many_arguments)]
fn left(
    op: Op, conj: bool, dico: Dico, stbchk: bool, a: MatRef<'_, f64>, b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>, mut d: MatMut<'_, f64>, v: &mut Ab09idSys<'_>,
) -> Result<()> {
    let job = if conj { ProjJob::ConjV } else { ProjJob::V };
    let mut op = op;
    let r = match &mut op {
        Op::Direct => ab09jv(job, dico, EvForm::Identity, stbchk, a, b, c.as_ref(), d.as_ref(), v.a.as_mut(), None, v.b.as_mut(), v.c.as_mut(), v.d.as_ref()),
        Op::Explicit([ai, bi, ci, di]) => ab09jv(job, dico, EvForm::Identity, stbchk, a, b, c.as_ref(), d.as_ref(), ai.as_mut(), None, bi.as_mut(), ci.as_mut(), di.as_ref()),
        Op::Descriptor([ai, ei, bi, ci, di]) => ab09jv(job, dico, EvForm::General, stbchk, a, b, c.as_ref(), d.as_ref(), ai.as_mut(), Some(ei.as_mut()), bi.as_mut(), ci.as_mut(), di.as_ref()),
    };
    let r = r.map_err(|e| map(e, &op, &LEFT))?;
    c.copy_from(r.cs.as_ref());
    d.copy_from(r.ds.as_ref());
    Ok(())
}

/// Right projection: B, D <- BS, DS of the stable projection of G*op(W) (AB09JW).
#[allow(clippy::too_many_arguments)]
fn right(
    op: Op, conj: bool, dico: Dico, stbchk: bool, a: MatRef<'_, f64>, mut b: MatMut<'_, f64>,
    c: MatRef<'_, f64>, mut d: MatMut<'_, f64>, w: &mut Ab09idSys<'_>,
) -> Result<()> {
    let job = if conj { KxJob::Conjugate } else { KxJob::Normal };
    let (mut bs, mut ds) = (b.to_owned(), d.to_owned());
    let mut op = op;
    let r = match &mut op {
        Op::Direct => ab09jw(job, dico, stbchk, a, &mut bs, c, &mut ds, w.a.as_mut(), None, w.b.as_mut(), w.c.as_mut(), w.d.as_ref()),
        Op::Explicit([ai, bi, ci, di]) => ab09jw(job, dico, stbchk, a, &mut bs, c, &mut ds, ai.as_mut(), None, bi.as_mut(), ci.as_mut(), di.as_ref()),
        Op::Descriptor([ai, ei, bi, ci, di]) => ab09jw(job, dico, stbchk, a, &mut bs, c, &mut ds, ai.as_mut(), Some(ei.as_mut()), bi.as_mut(), ci.as_mut(), di.as_ref()),
    };
    r.map_err(|e| map(e, &op, &RIGHT))?;
    b.copy_from(bs.as_ref());
    d.copy_from(ds.as_ref());
    Ok(())
}

/// Purpose: AB09JD computes a reduced order model `(Ar,Br,Cr,Dr)` of `(A,B,C,D)`
/// (N states, M inputs, P outputs) minimizing the Hankel norm of
/// `op(V)*(G-Gr)*op(W)`, op(X) = X, inv(X), conj(X) or conj(inv(X)) as selected by
/// `jobv`/`jobw`. `v` (NV states, P x P) and `w` (NW states, M x M) must be
/// invertible. Only the ALPHA-stable part is reduced; the unstable part is kept.
/// On exit the leading NR parts of `a`, `b`, `c` and `d` hold the reduced model.
/// The weights used directly are left in (generalized) Schur coordinates.
/// The result's `nmin` is the AB09CX minimal-realization order (not returned by
/// the Fortran, which leaves it in IWORK(1) without documenting it).
/// Rationale: Same sequence as the Fortran: TB01ID, TB01KD, AB08MD invertibility
/// check and AB09JV projection with op(V), AB08MD and AB09JW with op(W), AB09CX,
/// then AB09JV / AB09JW with the inverse weights on the reduced stable part.
/// Assumptions: The NRA of AB09CX (in/out in the Fortran) is its returned `nr`.
/// Constraints: Errors (`Computation { info }`) follow the Fortran INFO 1..21.
/// Reference: Req: SSS-AB09JD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09jd(
    jobv: Ab09jdWeightOp,
    jobw: Ab09jdWeightOp,
    jobinv: Ab09jdJobInv,
    dico: Dico,
    equil: Equil,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut v: Ab09idSys<'_>,
    mut w: Ab09idSys<'_>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09kdResult> {
    use Ab09jdWeightOp as W;
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let fixord = ordsel == OrdSel::Fixed;
    let lefti = matches!(jobv, W::Inverse | W::ConjInverse);
    let leftw = jobv != W::None;
    let conjv = matches!(jobv, W::Conj | W::ConjInverse);
    let righti = matches!(jobw, W::Inverse | W::ConjInverse);
    let rightw = jobw != W::None;
    let conjw = matches!(jobw, W::Conj | W::ConjInverse);
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
    }
    if (discr && !(0.0..=1.0).contains(&alpha)) || (!discr && alpha > 0.0) {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if a.ncols() != n || b.nrows() != n || c.ncols() != n || d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("A/B/C/D"));
    }
    check_weight(leftw, &v, p, "V")?;
    check_weight(rightw, &w, m, "W")?;
    if tol1 >= 1.0 {
        return Err(Error::IllegalArgument("TOL1"));
    }
    if (tol2 > 0.0 && !fixord && tol2 > tol1) || tol2 >= 1.0 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09kdResult { nr: 0, ns: 0, hsv: Vec::new(), nmin: 0, iwarn: 0 };
    if n.min(m).min(p) == 0 {
        return Ok(res);
    }
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let alpwrk = alpha_work(discr, alpha);
    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let nu = tb01kd(dico, Stdom::Unstable, Tb01ldJoba::General, alpwrk, a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut wr, &mut wi)
        .map_err(sep_err)?;
    let ns = n - nu;
    res.ns = ns;
    let mut iwarnl = 0;
    let nra = if fixord {
        if nr < nu {
            iwarnl = 2;
        }
        nr.saturating_sub(nu)
    } else {
        0
    };
    if ns == 0 {
        res.nr = nu;
        return Ok(res);
    }
    let mut a2 = a.as_mut().submatrix_mut(nu, nu, ns, ns);
    let mut b2 = b.as_mut().subrows_mut(nu, ns);
    let mut c2 = c.as_mut().subcols_mut(nu, ns);

    // Projections of op(V)*G1*op(W) containing the poles of G1.
    if leftw {
        if ab08md(true, v.a.as_ref(), v.b.as_ref(), v.c.as_ref(), v.d.as_ref(), 0.0)? != p {
            return Err(Error::Computation { info: 20, reason: "V is not invertible" });
        }
        let op = if lefti { inverse(&v, jobinv, &LEFT)? } else { Op::Direct };
        left(op, conjv, dico, true, a2.as_ref(), b2.as_ref(), c2.as_mut(), d.as_mut(), &mut v)?;
    }
    if rightw {
        if ab08md(true, w.a.as_ref(), w.b.as_ref(), w.c.as_ref(), w.d.as_ref(), 0.0)? != m {
            return Err(Error::Computation { info: 21, reason: "W is not invertible" });
        }
        let op = if righti { inverse(&w, jobinv, &RIGHT)? } else { Op::Direct };
        right(op, conjw, dico, true, a2.as_ref(), b2.as_mut(), c2.as_ref(), d.as_mut(), &mut w)?;
    }

    // Hankel-norm approximation of the weighted stable part.
    let cx = ab09cx(dico, ordsel, nra, a2.as_mut(), b2.as_mut(), c2.as_mut(), d.as_mut(), tol1, tol2)
        .map_err(|e| remap(e, |i| i + 5))?;
    res.iwarn = iwarnl.max(cx.iwarn);
    res.hsv = cx.hsv;
    res.nmin = cx.nminr;
    let nra = cx.nr;
    let ar = a2.as_ref().submatrix(0, 0, nra, nra);

    // Projections with the inverse operators on the reduced stable part.
    if leftw {
        let op = if !lefti { inverse(&v, jobinv, &LEFT)? } else { Op::Direct };
        left(op, conjv, dico, false, ar, b2.as_ref().subrows(0, nra), c2.as_mut().subcols_mut(0, nra), d.as_mut(), &mut v)?;
    }
    if rightw {
        let op = if !righti { inverse(&w, jobinv, &RIGHT)? } else { Op::Direct };
        right(op, conjw, dico, false, ar, b2.as_mut().subrows_mut(0, nra), c2.as_ref().subcols(0, nra), d.as_mut(), &mut w)?;
    }
    res.nr = nra + nu;
    Ok(res)
}
