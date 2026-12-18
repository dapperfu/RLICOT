//! AB13FD: complex stability radius beta(A) and its minimizing frequency (SSS-AB13FD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::ab13ed::ham_sq_eigs;
use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::m::mb03::mb03ny;
use faer::MatRef;

const MAXIT: usize = 50;

fn err_conv(e: Error) -> Error {
    match e {
        Error::Computation { .. } => Error::Computation { info: 2, reason: "the QR or SVD algorithm did not converge" },
        e => e,
    }
}

/// Purpose: `(beta, omega)`: beta(A) = min over real w of the smallest singular
/// value of `A - jwI` (an upper bound to accuracy `tol`), and the minimizing w.
/// Rationale: Byers' bisection switched to the Boyd-Balakrishnan modified bisection, as in the Fortran.
/// Assumptions: `a` is square; `tol < eps` is replaced by `eps`.
/// Returns `(beta, omega, within_tol)`; `within_tol = false` is the Fortran
/// INFO = 1 warning (beta is still an upper bound, e.g. when SVD rounding near
/// the minimum stops the iteration). INFO = 2: QR or SVD non-convergence.
/// Reference: Req: SSS-AB13FD, plans/20261218_173616_complete-slicot-port.md
pub fn ab13fd(a: MatRef<'_, f64>, tol: f64) -> Result<(f64, f64, bool)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let mut omega = 0.0;
    if n == 0 {
        return Ok((0.0, 0.0, true));
    }
    let sfmn = dlamch(Mach::SafeMin);
    let eps = dlamch(Mach::Eps);
    let tol1 = (eps * (2 * n) as f64).sqrt() * dlange(Norm::Frobenius, a);
    let tau = 1.0 + tol.max(eps);
    let mut kom = 2;
    let mut low = 0.0;
    let mut beta = mb03ny(omega, a)?.0;
    let mut itnum = 1;
    while itnum <= MAXIT && beta > tau * tol1.max(low) {
        let sigma = if kom == 2 { beta / tau } else { beta.sqrt() * tol1.max(low).sqrt() };
        let (wr, wi) = ham_sq_eigs(a, sigma).map_err(err_conv)?;
        kom = 0;
        let (mut om, mut om1, mut om2) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let mut t = wi[i].abs();
            if tol1 > sfmn {
                t /= tol1;
            }
            if wr[i] < 0.0 && t <= tol1 {
                kom += 1;
                om = (-wr[i]).sqrt();
                if kom == 1 {
                    om1 = om;
                }
                if kom == 2 {
                    om2 = om;
                }
            }
        }
        if kom == 0 {
            low = sigma;
        } else {
            if kom == 2 {
                om = om1 + (om2 - om1) / 2.0;
            } else if kom == 1 && itnum == 1 {
                om = om1 / 2.0;
                kom = 2;
            }
            let sv = mb03ny(om, a)?.0;
            if beta > sv {
                beta = sv;
                omega = om;
            } else {
                return Ok((beta, omega, false));
            }
        }
        itnum += 1;
    }
    Ok((beta, omega, beta <= tau * tol1.max(low)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn diagonal_stable() {
        // beta(diag(-1,-2)) = 1, attained at omega = 0.
        let a = mat![[-1.0, 0.0], [0.0, -2.0]];
        let (b, w, _) = ab13fd(a.as_ref(), 0.0).unwrap();
        assert!((b - 1.0).abs() < 1e-10 && w.abs() < 1e-6, "{b} {w}");
        assert_eq!(ab13fd(Mat::<f64>::zeros(0, 0).as_ref(), 0.0).unwrap(), (0.0, 0.0, true));
    }

    #[test]
    fn oscillatory() {
        // A = [-0.1 2; -2 -0.1]: eigenvalues -0.1 +- 2j, A normal, so beta = 0.1 at |omega| = 2.
        let a = mat![[-0.1, 2.0], [-2.0, -0.1]];
        let (b, w, _) = ab13fd(a.as_ref(), 0.0).unwrap();
        assert!((b - 0.1).abs() < 1e-8 && (w.abs() - 2.0).abs() < 1e-4, "{b} {w}");
    }
}
