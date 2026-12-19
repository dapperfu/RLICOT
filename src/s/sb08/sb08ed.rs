//! SB08ED: left coprime factorization with prescribed stability degree (SSS-SB08ED).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb08cd::sb08cd_dual;
use super::sb08dd::Sb08ddOut;
use super::sb08fd::sb08fd;
use crate::error::Result;
use crate::types::Dico;
use faer::MatMut;

/// Purpose: Port of SLICOT SB08ED. For `G = (A,B,C,D)` compute the left coprime
/// factorization `G = R^-1 * Q` whose poles lie in the `alpha`-stability region
/// (real part `alpha < 0`, or modulus `0 <= alpha < 1` when discrete). On exit `a`,
/// `b`, `c`, `d` hold Q in their leading NQ parts (AQ upper real Schur), `br` (n x p)
/// holds `Z'*H` in its leading NQ rows and `dr` = I (p x p).
/// Rationale: Same dual / SB08FD / TB01XD sequence as the Fortran so results match within rounding.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n, `d` p x m, `br` n x p, `dr` p x p.
/// Constraints: Errors as SB08FD (`IllegalArgument("ALPHA")`, `Computation{info:1..2}`).
/// Reference: Req: SSS-SB08ED, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb08ed(
    dico: Dico,
    alpha: f64,
    a: MatMut<'_, f64>,
    b: MatMut<'_, f64>,
    c: MatMut<'_, f64>,
    d: MatMut<'_, f64>,
    br: MatMut<'_, f64>,
    dr: MatMut<'_, f64>,
    tol: f64,
) -> Result<Sb08ddOut> {
    let discr = dico == Dico::Discrete;
    if (discr && !(0.0..1.0).contains(&alpha)) || (!discr && alpha >= 0.0) {
        return Err(crate::error::Error::IllegalArgument("ALPHA"));
    }
    sb08cd_dual(a, b, c, d, br, dr, |a, b, c, d, cr, dr| sb08fd(dico, alpha, a, b, c, d.as_ref(), cr, dr, tol))
}
