//! AB09GD: coprime factor Singular Perturbation Approximation model reduction (SSS-AB09GD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09bx, Ab09axJob, Ab09fdFact, Ab09fdJobcf, Ab09fdResult, OrdSel};
use crate::a::ab09::ab09fd::{ab09fd_core, check_common, empty, Reduced};
use crate::error::{Error, Result};
use crate::types::Dico;
use faer::MatMut;

/// Purpose: Port of SLICOT AB09GD. Reduce `(A,B,C,D)` with the square-root
/// (`Ab09axJob::Balanced`) or balancing-free (`BalancingFree`) Singular Perturbation
/// Approximation applied to a stable left/right coprime factorization of G. On exit
/// the leading NR parts of `a`, `b`, `c` and all of `d` hold `(Ar, Br, Cr, Dr)`.
/// `tol1` selects NR for `OrdSel::Auto`, `tol2` the minimal-realization order,
/// `tol3` is the controllability/observability tolerance of the factorization.
/// Rationale: Same TB01ID / SB08xD / AB09BX / SB08GD|HD sequence as the Fortran.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n, `d` p x m.
/// Constraints: Errors as [`crate::a::ab09::ab09fd`]; `tol2 > 0` must not exceed `tol1`.
/// Reference: Req: SSS-AB09GD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09gd(
    dico: Dico,
    jobcf: Ab09fdJobcf,
    fact: Ab09fdFact,
    jobmr: Ab09axJob,
    equil: bool,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    a: MatMut<'_, f64>,
    b: MatMut<'_, f64>,
    c: MatMut<'_, f64>,
    d: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
    tol3: f64,
) -> Result<Ab09fdResult> {
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    check_common(dico, fact, ordsel, nr, alpha, &a, &b, &c)?;
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    if n.min(m).min(p) == 0 {
        return Ok(empty());
    }
    ab09fd_core(dico, jobcf, fact, equil, alpha, a, b, c, d, tol3, true, |a, b, c, d, t, ti| {
        let r = ab09bx(dico, jobmr, ordsel, nr, a, b, c, d, t, ti, tol1, tol2)?;
        Ok(Reduced { nr: r.nr, hsv: r.hsv, nminr: r.nminr, iwarn: r.iwarn })
    })
}
