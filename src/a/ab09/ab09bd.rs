//! AB09BD: Singular Perturbation Approximation model reduction of a stable system (driver: TB01ID, TB01WD, AB09BX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ad_schur, ab09bx, Ab09axJob, Ab09bxResult, OrdSel};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// AB09BD: reduced order model `(Ar,Br,Cr,Dr)` of the stable system
/// `(A,B,C,D)` by the square-root (`Balanced`) or balancing-free square-root
/// (`BalancingFree`) Singular Perturbation Approximation method. `tol1`
/// selects NR for `OrdSel::Auto`; `tol2` (<= `tol1` when positive) sets the
/// minimal realization order.
///
/// Errors: `Computation` 1 (Schur reduction failed), 2 (A unstable), 3 (HSV SVD failed).
///
/// Purpose: Driver for AB09BX on a general state matrix.
/// Rationale: Same step order as the Fortran (TB01ID with MAXRED = 100, TB01WD, AB09BX; INFO = IERR + 1).
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09bd(
    dico: Dico,
    job: Ab09axJob,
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
    let (mut t, mut ti) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
    ab09bx(dico, job, ordsel, nr, a, b, c, d, t.as_mut(), ti.as_mut(), tol1, tol2).map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 1, reason },
        e => e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn spa_preserves_dc_gain() {
        let mut a = mat![[-1.0, 0.0], [0.0, -50.0]];
        let mut b = mat![[1.0], [1.0]];
        let mut c = mat![[1.0, 1.0]];
        let mut d = mat![[0.0]];
        let r = ab09bd(Dico::Continuous, Ab09axJob::BalancingFree, Equil::Scale, OrdSel::Fixed, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0, 0.0)
            .unwrap();
        assert_eq!(r.nr, 1);
        let g = d[(0, 0)] - c[(0, 0)] * b[(0, 0)] / a[(0, 0)];
        assert!((g - 1.02).abs() < 1e-10, "{g}");
    }

    #[test]
    fn rejects_tol2() {
        let (mut a, mut b, mut c, mut d) = (Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1));
        let r = ab09bd(Dico::Continuous, Ab09axJob::Balanced, Equil::NoScale, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 0.2);
        assert!(matches!(r, Err(Error::IllegalArgument("TOL2"))));
    }
}
