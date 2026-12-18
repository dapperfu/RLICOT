//! MB02OD: triangular matrix equation solved only if A is well conditioned (SSS-MB02OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlange::Norm;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// Purpose: Solve `op(a) x = alpha b` (`Side::Left`) or `x op(a) = alpha b`
/// (`Side::Right`) when RCOND of `a` exceeds `tol`, overwriting `b` with `x`.
/// Rationale: Returns RCOND = 1 / (norm(a) norm(inv(a))) estimated by DTRCON in
/// `norm` (`Norm::One` or `Norm::Inf`); `tol <= 0` means `k*k*EPS`.
/// Constraints: RCOND <= tol gives INFO = 1 and leaves `b` unchanged.
/// Reference: Req: SSS-MB02OD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02od(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    norm: Norm,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    tol: f64,
) -> Result<f64> {
    let k = match side {
        Side::Left => b.nrows(),
        Side::Right => b.ncols(),
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    };
    if norm != Norm::One && norm != Norm::Inf {
        return Err(Error::IllegalArgument("NORM"));
    }
    if a.nrows() != k || a.ncols() != k {
        return Err(Error::IllegalArgument("A"));
    }
    if k == 0 {
        return Ok(1.0);
    }
    let toldef = if tol <= 0.0 { (k * k) as f64 * EPS } else { tol };
    let rcond = dtrcon(norm, uplo, diag, a);
    if rcond > toldef {
        dtrsm(side, uplo, trans, diag, alpha, a, b);
        Ok(rcond)
    } else {
        Err(Error::Computation { info: 1, reason: "A is numerically singular" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_and_rejects_singular() {
        let a = mat![[2.0, 1.0], [0.0, 4.0]];
        let mut b = mat![[4.0], [8.0]];
        let rc = mb02od(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, Norm::One, 1.0, a.as_ref(), b.as_mut(), 0.0).unwrap();
        assert!(rc > 0.0 && rc <= 1.0);
        let d: Mat<f64> = &b - &mat![[1.0], [2.0]];
        assert!(d.norm_max() < 1e-15);
        let s = mat![[1.0, 1.0], [0.0, 1e-20]];
        let r = mb02od(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, Norm::Inf, 1.0, s.as_ref(), Mat::<f64>::zeros(1, 2).as_mut(), 0.0);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
    }
}
