//! AB09ED: optimal Hankel-norm approximation reduction for the ALPHA-stable part of a system.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09cx, ab09md_check, ab09md_split, OrdSel};
use crate::error::{Error, Result};
use crate::types::Dico;
use faer::MatMut;

/// Result of [`ab09ed`].
#[derive(Debug, Clone)]
pub struct Ab09edResult {
    /// Order NR of the reduced model (unstable part included).
    pub nr: usize,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// Minimal realization order of the stable part (Fortran IWORK(1)); 0 when no stable reduction ran.
    pub nminr: usize,
    /// Hankel singular values of the ALPHA-stable part (length NS, decreasing).
    pub hsv: Vec<f64>,
    /// IWARN: 1 = stable order reduced because of negligible HSV, 2 = NR < NU.
    pub iwarn: i32,
}

/// AB09ED: reduced order model `(Ar,Br,Cr,Dr)` of `(A,B,C,D)` (`a` n x n,
/// `b` n x m, `c` p x n, `d` p x m, overwritten) by the optimal Hankel-norm
/// approximation of the ALPHA-stable part; the ALPHA-unstable part (order NU)
/// is kept. `tol1` selects the order for `OrdSel::Auto`; `tol2` (<= `tol1`
/// when positive) bounds the minimal order.
///
/// Errors: `Computation` 1 (Schur reduction failed), 2 (block separation
/// failed), 3 (stable part not stable), 4 (HSV SVD failed), 5 (Schur
/// reduction in AB09CX failed), 6 (stable part order differs from NR).
///
/// Purpose: Port of SLICOT AB09ED.
/// Rationale: Same steps as the Fortran: TB01ID, TB01KD ('Unstable'), AB09CX on the stable block (INFO = IERR + 2).
/// Assumptions: alpha <= 0 (continuous) or 0 <= alpha <= 1 (discrete).
/// Constraints: no workspace arguments; HSV holds NS values.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09ed(
    dico: Dico,
    equil: bool,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09edResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    ab09md_check(dico, ordsel, nr, alpha, n, a.ncols(), b.nrows(), c.ncols())?;
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09edResult { nr: 0, ns: 0, nminr: 0, hsv: Vec::new(), iwarn: 0 };
    if n.min(m).min(p) == 0 {
        return Ok(res);
    }
    let nu = ab09md_split(dico, equil, alpha, a.as_mut(), b.as_mut(), c.as_mut())?;
    let fixord = ordsel == OrdSel::Fixed;
    let ns = n - nu;
    let (nra, iwarnl) = if fixord { (nr.saturating_sub(nu), if nr < nu { 2 } else { 0 }) } else { (0, 0) };
    res.ns = ns;
    if ns == 0 {
        res.nr = nu;
        return Ok(res);
    }
    let r = ab09cx(
        dico,
        ordsel,
        nra,
        a.as_mut().submatrix_mut(nu, nu, ns, ns),
        b.as_mut().submatrix_mut(nu, 0, ns, m),
        c.as_mut().submatrix_mut(0, nu, p, ns),
        d.as_mut(),
        tol1,
        tol2,
    )
    .map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 2, reason },
        e => e,
    })?;
    res.nr = r.nr + nu;
    res.nminr = r.nminr;
    res.hsv = r.hsv;
    res.iwarn = r.iwarn.max(iwarnl);
    Ok(res)
}
