//! AB09ND: Singular Perturbation Approximation reduction for the ALPHA-stable part of a system.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09bx, ab09md_check, ab09md_split, Ab09axJob, OrdSel};
use crate::error::{Error, Result};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Result of [`ab09nd`].
#[derive(Debug, Clone)]
pub struct Ab09ndResult {
    /// Order NR of the reduced model (unstable part included).
    pub nr: usize,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// NMINR of the stable part (Fortran IWORK(1)); 0 when no stable reduction ran.
    pub nminr: usize,
    /// Hankel singular values of the ALPHA-stable part (length NS, decreasing).
    pub hsv: Vec<f64>,
    /// IWARN: 1 = stable order reduced because of negligible HSV, 2 = NR < NU.
    pub iwarn: i32,
}

/// AB09ND: reduced order model `(Ar,Br,Cr,Dr)` of `(A,B,C,D)` (`a` n x n,
/// `b` n x m, `c` p x n, `d` p x m, overwritten) by the (balancing-free)
/// square-root Singular Perturbation Approximation on the ALPHA-stable part;
/// the ALPHA-unstable part (order NU) is kept. `tol1` selects the order for
/// `OrdSel::Auto`; `tol2` (<= `tol1` when positive) bounds the minimal order.
///
/// Errors: `Computation` 1 (Schur reduction failed), 2 (block separation
/// failed), 3 (stable part not stable / SB03OU), 4 (SVD failed).
///
/// Purpose: Port of SLICOT AB09ND.
/// Rationale: Same steps as the Fortran: TB01ID, TB01KD ('Unstable'), AB09BX on the stable block.
/// Assumptions: alpha <= 0 (continuous) or 0 <= alpha <= 1 (discrete).
/// Constraints: no workspace arguments; HSV holds NS values.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09nd(
    dico: Dico,
    job: Ab09axJob,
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
) -> Result<Ab09ndResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    ab09md_check(dico, ordsel, nr, alpha, n, a.ncols(), b.nrows(), c.ncols())?;
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09ndResult { nr: 0, ns: 0, nminr: 0, hsv: Vec::new(), iwarn: 0 };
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
    let (mut t, mut ti) = (Mat::<f64>::zeros(ns, ns), Mat::<f64>::zeros(ns, ns));
    let r = ab09bx(
        dico,
        job,
        ordsel,
        nra,
        a.as_mut().submatrix_mut(nu, nu, ns, ns),
        b.as_mut().submatrix_mut(nu, 0, ns, m),
        c.as_mut().submatrix_mut(0, nu, p, ns),
        d.as_mut(),
        t.as_mut(),
        ti.as_mut(),
        tol1,
        tol2,
    )
    .map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 1, reason },
        e => e,
    })?;
    res.nr = r.nr + nu;
    res.nminr = r.nminr;
    res.hsv = r.hsv;
    res.iwarn = r.iwarn.max(iwarnl);
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn full_order_keeps_dc_gain() {
        let mut a = mat![[1.0, 0.0, 0.0], [0.0, -1.0, 0.3], [0.0, 0.0, -2.0]];
        let mut b = mat![[1.0], [1.0], [1.0]];
        let mut c = mat![[1.0, 1.0, 1.0]];
        let mut d = mat![[0.0]];
        let r = ab09nd(Dico::Continuous, Ab09axJob::BalancingFree, false, OrdSel::Fixed, 3, 0.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0, 0.0)
            .unwrap();
        assert_eq!((r.nr, r.ns, r.iwarn), (3, 2, 0));
        assert!(d[(0, 0)].abs() < 1e-12);
    }
}
