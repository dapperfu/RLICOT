//! AB09MD: Balance & Truncate model reduction for the ALPHA-stable part of a system.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ax, Ab09axJob, OrdSel, Stdom};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::t::tb01::{tb01id, tb01kd, BalanceJob, Tb01ldJoba};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Result of [`ab09md`] and [`ab09nd`](crate::a::ab09::ab09nd).
#[derive(Debug, Clone)]
pub struct Ab09mdResult {
    /// Order NR of the reduced model (unstable part included).
    pub nr: usize,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// Hankel singular values of the ALPHA-stable part (length NS, decreasing;
    /// zeros where the Fortran leaves HSV unset).
    pub hsv: Vec<f64>,
    /// IWARN: 1 = stable order reduced because of negligible HSV, 2 = NR < NU (NR set to NU).
    pub iwarn: i32,
}

/// Purpose: Shared TB01ID / TB01KD front end of AB09MD and AB09ND: scale (if
/// `equil`), correct ALPHA, and split A into the ALPHA-unstable block (leading
/// NU) and the ALPHA-stable block. Returns NU.
/// Rationale: Both drivers have identical steps up to the stable-part reduction.
/// Assumptions: dimensions were checked by the caller.
/// Constraints: TB01KD info 1/2 maps to `Computation{info:1}`, info 3 to `info:2`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09md_split(
    dico: Dico,
    equil: bool,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<usize> {
    let n = a.nrows();
    if equil {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let mut alpwrk = alpha;
    if dico == Dico::Discrete {
        if alpha == 1.0 {
            alpwrk = 1.0 - EPS.sqrt();
        }
    } else if alpha == 0.0 {
        alpwrk = -EPS.sqrt();
    }
    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    tb01kd(dico, Stdom::Unstable, Tb01ldJoba::General, alpwrk, a, b, c, u.as_mut(), &mut wr, &mut wi).map_err(|e| match e {
        Error::Computation { info: 3, .. } => {
            Error::Computation { info: 2, reason: "the separation of the ALPHA-stable/unstable diagonal blocks failed" }
        }
        Error::Computation { .. } => Error::Computation { info: 1, reason: "the reduction of A to real Schur form failed" },
        e => e,
    })
}

/// Purpose: Shared argument checks of AB09MD and AB09ND (dimensions, NR, ALPHA).
/// Rationale: Same order as the Fortran tests.
/// Assumptions: none.
/// Constraints: returns `IllegalArgument` naming the offending argument.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09md_check(dico: Dico, ordsel: OrdSel, nr: usize, alpha: f64, n: usize, a_cols: usize, b_rows: usize, c_cols: usize) -> Result<()> {
    let discr = dico == Dico::Discrete;
    if ordsel == OrdSel::Fixed && nr > n {
        return Err(Error::IllegalArgument("NR"));
    }
    if (discr && !(0.0..=1.0).contains(&alpha)) || (!discr && alpha > 0.0) || alpha.is_nan() {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if a_cols != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b_rows != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c_cols != n {
        return Err(Error::IllegalArgument("C"));
    }
    Ok(())
}

/// AB09MD: reduced order model `(Ar,Br,Cr)` of `(A,B,C)` (`a` n x n, `b` n x m,
/// `c` p x n, overwritten; the reduced model is in the leading NR parts) by
/// Balance & Truncate on the ALPHA-stable part; the ALPHA-unstable part (order
/// NU) is kept. `nr` is the desired order for `OrdSel::Fixed`; `tol` the HSV
/// threshold for `OrdSel::Auto`. `equil` scales (A,B,C) with TB01ID first.
///
/// Errors: `Computation` 1 (Schur reduction failed), 2 (block separation
/// failed), 3 (stable part not stable / SB03OU), 4 (SVD failed).
///
/// Purpose: Port of SLICOT AB09MD.
/// Rationale: Same steps as the Fortran: TB01ID, TB01KD ('Unstable'), AB09AX on the stable block.
/// Assumptions: alpha <= 0 (continuous) or 0 <= alpha <= 1 (discrete).
/// Constraints: no workspace arguments; HSV holds NS values.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09md(
    dico: Dico,
    job: Ab09axJob,
    equil: bool,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ab09mdResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    ab09md_check(dico, ordsel, nr, alpha, n, a.ncols(), b.nrows(), c.ncols())?;
    if n.min(m).min(p) == 0 {
        return Ok(Ab09mdResult { nr: 0, ns: 0, hsv: Vec::new(), iwarn: 0 });
    }
    let nu = ab09md_split(dico, equil, alpha, a.as_mut(), b.as_mut(), c.as_mut())?;
    let fixord = ordsel == OrdSel::Fixed;
    let ns = n - nu;
    let (nra, iwarnl) = if fixord { (nr.saturating_sub(nu), if nr < nu { 2 } else { 0 }) } else { (0, 0) };
    if ns == 0 {
        return Ok(Ab09mdResult { nr: nu, ns, hsv: Vec::new(), iwarn: 0 });
    }
    let (mut t, mut ti) = (Mat::<f64>::zeros(ns, ns), Mat::<f64>::zeros(ns, ns));
    let r = ab09ax(
        dico,
        job,
        ordsel,
        nra,
        a.as_mut().submatrix_mut(nu, nu, ns, ns),
        b.as_mut().submatrix_mut(nu, 0, ns, m),
        c.as_mut().submatrix_mut(0, nu, p, ns),
        t.as_mut(),
        ti.as_mut(),
        tol,
    )
    .map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 1, reason },
        e => e,
    })?;
    Ok(Ab09mdResult { nr: r.nr + nu, ns, hsv: r.hsv, iwarn: r.iwarn.max(iwarnl) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn keeps_unstable_part() {
        let mut a = mat![[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -50.0]];
        let mut b = mat![[1.0], [1.0], [0.01]];
        let mut c = mat![[1.0, 1.0, 0.01]];
        let r = ab09md(Dico::Continuous, Ab09axJob::Balanced, false, OrdSel::Fixed, 2, 0.0, a.as_mut(), b.as_mut(), c.as_mut(), 0.0)
            .unwrap();
        assert_eq!((r.nr, r.ns, r.iwarn), (2, 2, 0));
        assert!((a[(0, 0)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_positive_alpha() {
        let mut a = Mat::<f64>::zeros(1, 1);
        let (mut b, mut c) = (Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1));
        let r = ab09md(Dico::Continuous, Ab09axJob::Balanced, false, OrdSel::Auto, 0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), 0.0);
        assert!(matches!(r, Err(Error::IllegalArgument("ALPHA"))));
    }
}
