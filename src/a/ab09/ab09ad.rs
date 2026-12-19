//! AB09AD: Balance & Truncate model reduction of a stable system (driver: TB01ID, TB01WD, AB09AX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ax, Ab09axJob, Ab09axResult, OrdSel};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::t::tb01::{tb01id, tb01wd, BalanceJob};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Purpose: Shared front end of AB09AD/AB09BD: optional TB01ID scaling and TB01WD Schur reduction.
/// Rationale: Both drivers run the same two steps; a TB01WD failure maps to INFO = 1.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09ad_schur(
    equil: Equil,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    tb01wd(a, b, c, u.as_mut(), &mut wr, &mut wi)
        .map_err(|_| Error::Computation { info: 1, reason: "the reduction of A to real Schur form failed" })
}

/// AB09AD: reduced order model `(Ar,Br,Cr)` of the stable system `(A,B,C)` by
/// the square-root (`Balanced`) or balancing-free square-root (`BalancingFree`)
/// Balance & Truncate method. On exit the leading NR parts of `a` (real Schur
/// form is not kept), `b`, `c` hold the reduced model.
///
/// Errors: `Computation` 1 (Schur reduction failed), 2 (A unstable), 3 (HSV SVD failed).
///
/// Purpose: Driver for AB09AX on a general state matrix.
/// Rationale: Same step order as the Fortran (TB01ID with MAXRED = 100, TB01WD, AB09AX; INFO = IERR + 1).
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09ad(
    dico: Dico,
    job: Ab09axJob,
    equil: Equil,
    ordsel: OrdSel,
    nr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ab09axResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let fixord = ordsel == OrdSel::Fixed;
    if fixord && nr > n {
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
    if n.min(m).min(p) == 0 || (fixord && nr == 0) {
        return Ok(Ab09axResult { nr: 0, hsv: vec![0.0; n], iwarn: 0 });
    }
    ab09ad_schur(equil, a.as_mut(), b.as_mut(), c.as_mut())?;
    let (mut t, mut ti) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
    ab09ax(dico, job, ordsel, nr, a, b, c, t.as_mut(), ti.as_mut(), tol).map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 1, reason },
        e => e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn auto_order_drops_weak_mode() {
        let mut a = mat![[-1.0, 0.0], [0.0, -50.0]];
        let mut b = mat![[1.0], [1e-4]];
        let mut c = mat![[1.0, 1e-4]];
        let r = ab09ad(Dico::Continuous, Ab09axJob::Balanced, Equil::NoScale, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), 1e-3)
            .unwrap();
        assert_eq!(r.nr, 1);
        assert!((a[(0, 0)] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_nr() {
        let (mut a, mut b, mut c) = (Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 1), Mat::<f64>::zeros(1, 2));
        let r = ab09ad(Dico::Continuous, Ab09axJob::Balanced, Equil::NoScale, OrdSel::Fixed, 3, a.as_mut(), b.as_mut(), c.as_mut(), 0.0);
        assert!(matches!(r, Err(Error::IllegalArgument("NR"))));
    }
}
