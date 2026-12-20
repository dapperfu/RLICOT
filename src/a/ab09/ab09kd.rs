//! AB09KD: frequency-weighted optimal Hankel-norm approximation (SSS-AB09KD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab07::ab07nd;
use crate::a::ab09::{ab09cx, ab09kx, Ab09idSys, Ab09iyWeight, KxJob, OrdSel, Stdom, WeightSys};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::t::tb01::{tb01id, tb01kd, BalanceJob, Tb01ldJoba};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Result of [`ab09kd`] and [`crate::a::ab09::ab09jd`].
#[derive(Debug, Clone)]
pub struct Ab09kdResult {
    /// Order NR of the reduced model (ALPHA-unstable part included).
    pub nr: usize,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// The NS Hankel singular values of the weighted stable part, decreasing.
    pub hsv: Vec<f64>,
    /// NMIN, order of the minimal realization of the weighted stable part (Fortran IWORK(1)).
    pub nmin: usize,
    /// IWARN: 0, 1 (NR > NMIN, NR set to NMIN), 2 (NR < NU, NR set to NU).
    pub iwarn: i32,
}

pub(crate) fn as_kx<'a>(s: &'a mut Ab09idSys<'_>) -> WeightSys<'a> {
    WeightSys { a: s.a.as_mut(), b: s.b.as_mut(), c: s.c.as_mut(), d: s.d.as_ref() }
}

/// Purpose: AB09KD computes a reduced order model `(Ar,Br,Cr,Dr)` of `(A,B,C,D)`
/// (N states, M inputs, P outputs) minimizing the Hankel norm of `V*(G-Gr)*W`
/// (`job = Normal`, V and W antistable) or `conj(V)*(G-Gr)*conj(W)` (`job =
/// Conjugate`, V and W stable). `v` (NV states, P x P) and `w` (NW states, M x M)
/// are the weights, used according to `weight`; their DV, DW must be invertible.
/// Only the ALPHA-stable part is reduced; the unstable part is kept. On exit the
/// leading NR parts of `a`, `b`, `c` and `d` hold the reduced model, and the used
/// weights hold the realizations of their inverses (Schur coordinates).
/// Rationale: Same sequence as the Fortran: TB01ID, TB01KD, AB09KX, AB09CX, AB07ND
/// on V and W, and AB09KX again on the reduced stable part.
/// Assumptions: An AB07ND RCOND < EPS warning (Fortran IERR = M+1) is an error, as in the Fortran. The NRA of AB09CX (in/out in the Fortran) is its returned `nr`.
/// Constraints: Errors (`Computation { info }`): 1 ordered Schur form of A failed,
/// 2 separation failed, 3/4 Schur form of the weight (or its inverse) failed, 5/6 V/W
/// not (anti)stable, 7-9 AB09CX failures, 10/11 DV/DW singular, 12/13 Sylvester
/// equation for V/W failed.
/// Reference: Req: SSS-AB09KD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09kd(
    job: KxJob,
    dico: Dico,
    weight: Ab09iyWeight,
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
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let fixord = ordsel == OrdSel::Fixed;
    let leftw = matches!(weight, Ab09iyWeight::Left | Ab09iyWeight::Both);
    let rightw = matches!(weight, Ab09iyWeight::Right | Ab09iyWeight::Both);
    let frwght = leftw || rightw;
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
    if tol2 > 0.0 && !fixord && tol2 > tol1 {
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
    if ns == 0 {
        res.nr = nu;
        return Ok(res);
    }
    let mut a2 = a.as_mut().submatrix_mut(nu, nu, ns, ns);
    let mut b2 = b.as_mut().subrows_mut(nu, ns);
    let mut c2 = c.as_mut().subcols_mut(nu, ns);

    // Stable projection of the weighted ALPHA-stable part.
    if frwght {
        let iwarnl = ab09kx(
            job, dico, a2.as_ref(), b2.as_mut(), c2.as_mut(), d.as_mut(),
            leftw.then(|| as_kx(&mut v)), rightw.then(|| as_kx(&mut w)),
        )
        .map_err(|e| remap(e, |i| i + 2))?;
        if iwarnl != 0 {
            let info = if iwarnl == 1 || iwarnl == 3 { 5 } else { 6 };
            return Err(Error::Computation { info, reason: "a weight is not (anti)stable as required" });
        }
    }

    // Hankel-norm approximation of the weighted stable part.
    let mut iwarnl = 0;
    let nra = if fixord {
        let nra = nr.saturating_sub(nu);
        if nra == 0 {
            iwarnl = 2;
        }
        nra
    } else {
        0
    };
    let cx = ab09cx(dico, ordsel, nra, a2.as_mut(), b2.as_mut(), c2.as_mut(), d.as_mut(), tol1, tol2)
        .map_err(|e| remap(e, |i| i + 5))?;
    res.iwarn = cx.iwarn.max(iwarnl);
    res.hsv = cx.hsv;
    res.nmin = cx.nminr;
    let nra = cx.nr;

    // Inverses of V and W.
    if leftw {
        let (_, warn) = ab07nd(v.a.as_mut(), v.b.as_mut(), v.c.as_mut(), v.d.as_mut())
            .map_err(|e| remap(e, |_| 10))?;
        if warn {
            return Err(Error::Computation { info: 10, reason: "feedthrough of the weight is numerically singular" });
        }
    }
    if rightw {
        let (_, warn) = ab07nd(w.a.as_mut(), w.b.as_mut(), w.c.as_mut(), w.d.as_mut())
            .map_err(|e| remap(e, |_| 11))?;
        if warn {
            return Err(Error::Computation { info: 11, reason: "feedthrough of the weight is numerically singular" });
        }
    }

    // Stable projection of the weighted reduced ALPHA-stable part.
    if frwght {
        ab09kx(
            job, dico, a2.as_ref().submatrix(0, 0, nra, nra), b2.as_mut().subrows_mut(0, nra),
            c2.as_mut().subcols_mut(0, nra), d.as_mut(),
            leftw.then(|| as_kx(&mut v)), rightw.then(|| as_kx(&mut w)),
        )
        .map_err(|e| remap(e, |i| if i <= 2 { i + 2 } else { i + 9 }))?;
    }
    res.nr = nra + nu;
    Ok(res)
}

pub(crate) fn check_weight(used: bool, s: &Ab09idSys<'_>, k: usize, name: &'static str) -> Result<()> {
    if !used {
        return Ok(());
    }
    let nk = s.a.nrows();
    if s.a.ncols() != nk || s.b.nrows() != nk || s.b.ncols() != k || s.c.nrows() != k || s.c.ncols() != nk
        || s.d.nrows() != k || s.d.ncols() != k
    {
        return Err(Error::IllegalArgument(name));
    }
    Ok(())
}

/// ALPHA moved inside the stability domain by sqrt(eps) on its boundary (Fortran ALPWRK).
pub(crate) fn alpha_work(discr: bool, alpha: f64) -> f64 {
    if discr && alpha == 1.0 {
        1.0 - EPS.sqrt()
    } else if !discr && alpha == 0.0 {
        -EPS.sqrt()
    } else {
        alpha
    }
}

pub(crate) fn sep_err(e: Error) -> Error {
    match e {
        Error::Computation { info: 3, .. } => {
            Error::Computation { info: 2, reason: "separation of the ALPHA-stable/unstable blocks failed" }
        }
        Error::Computation { .. } => Error::Computation { info: 1, reason: "ordered real Schur form of A failed" },
        e => e,
    }
}

pub(crate) fn remap(e: Error, f: impl Fn(i32) -> i32) -> Error {
    match e {
        Error::Computation { info, reason } => Error::Computation { info: f(info), reason },
        e => e,
    }
}
