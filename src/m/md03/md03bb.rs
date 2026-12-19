//! MD03BB: LMPARM callback of MD03BD for a full Jacobian; a thin wrapper of
//! MD03BY (SSS-MD03BB).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::Result;
use crate::m::mb02::RankCond;
use crate::m::md03::md03by::{md03by, Md03by};
use faer::MatMut;

/// Purpose: Compute the Levenberg-Marquardt parameter and step for the
/// n-by-n upper triangular `r` of `A*P = Q*R` (see [`md03by`]). The
/// returned `rank` is the Fortran RANKS(1) on exit (rank of S).
/// Rationale: The Fortran IPAR/LIPAR are unused and dropped; the workspace
/// is internal.
/// Assumptions: `ipvt` is zero-based.
/// Reference: Req: SSS-MD03BB, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn md03bb(
    cond: RankCond,
    r: MatMut<'_, f64>,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: f64,
    tol: f64,
) -> Result<Md03by> {
    md03by(cond, r, ipvt, diag, qtb, delta, par, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use faer::mat;

    #[test]
    fn matches_md03by() {
        let r0 = mat![[3.0, 1.0, 0.5], [0.0, 2.0, -1.0], [0.0, 0.0, 1.5]];
        let (p, d, q) = ([1usize, 0, 2], [1.0, 2.0, 0.5], [1.0, -2.0, 3.0]);
        let mut r1 = r0.clone();
        let mut r2 = r0.clone();
        let a = md03bb(RankCond::Estimate, r1.as_mut(), &p, &d, &q, 0.5, 0.0, 0.0).unwrap();
        let b = md03by(RankCond::Estimate, r2.as_mut(), &p, &d, &q, 0.5, 0.0, 0.0).unwrap();
        assert_eq!(a, b);
        assert_eq!(r1, r2);
    }

    #[test]
    fn rejects_bad_delta() {
        let mut r = mat![[1.0]];
        let e = md03bb(RankCond::ZeroDiagonal, r.as_mut(), &[0], &[1.0], &[1.0], 0.0, 0.0, 0.0);
        assert!(matches!(e, Err(Error::IllegalArgument(_))));
    }
}
