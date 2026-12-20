//! AB09CD: optimal Hankel-norm approximation model reduction of a stable system (driver: TB01ID, TB01WD, AB09CX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ad_schur, ab09cx, Ab09bxResult, OrdSel};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::types::Dico;
use faer::MatMut;

/// AB09CD: reduced order model `(Ar,Br,Cr,Dr)` of the stable system
/// `(A,B,C,D)` (`a` n x n, `b` n x m, `c` p x n, `d` p x m, overwritten) by
/// the optimal Hankel-norm approximation method. `tol1` selects NR for
/// `OrdSel::Auto`; `tol2` (<= `tol1` when positive) sets the minimal
/// realization order. On exit the leading NR part of `a` is in real Schur form.
///
/// Errors: `Computation` 1 (Schur reduction failed), 2 (A unstable),
/// 3 (HSV SVD failed), 4 (Schur reduction / separation in AB09CX failed),
/// 5 (stable part order differs from NR).
///
/// Purpose: Port of SLICOT AB09CD.
/// Rationale: Same step order as the Fortran (TB01ID with MAXRED = 100, TB01WD, AB09CX; INFO = IERR + 1).
/// Assumptions: A is stable.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09cd(
    dico: Dico,
    equil: Equil,
    ordsel: OrdSel,
    nr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09bxResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if ordsel == OrdSel::Fixed && nr > n {
        return Err(Error::IllegalArgument("NR"));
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
    if tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    if n.min(m).min(p) == 0 {
        return Ok(Ab09bxResult { nr: 0, nminr: 0, hsv: vec![0.0; n], iwarn: 0 });
    }
    ab09ad_schur(equil, a.as_mut(), b.as_mut(), c.as_mut())?;
    ab09cx(dico, ordsel, nr, a, b, c, d, tol1, tol2).map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 1, reason },
        e => e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn rejects_tol2() {
        let (mut a, mut b, mut c, mut d) = (Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1));
        let r = ab09cd(Dico::Continuous, Equil::NoScale, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 0.2);
        assert!(matches!(r, Err(Error::IllegalArgument("TOL2"))));
    }
}
