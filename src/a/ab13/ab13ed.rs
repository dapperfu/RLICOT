//! AB13ED: bounds on the distance of a real matrix to complex matrices with imaginary-axis eigenvalues (SSS-AB13ED).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dgebal::dgebal_scale;
use crate::la::dgees::dgees;
use crate::la::dlange::{dlange, Norm};
use crate::m::mb04::{mb04zd, Compu};
use faer::{Mat, MatRef};

/// Purpose: eigenvalues `(wr, wi)` of `A'^2 + G'F'`, where `[A' G'; F' -A'^T]` is the
/// square-reduced form (MB04ZD) of `H(sigma) = [A -sigma I; sigma I -A^T]`.
/// Rationale: shared by AB13ED and AB13FD; DGEBAL scaling and the LAPACK QR
/// iteration (via DGEES) are kept because the bisection decisions of AB13FD
/// depend on rounding-level eigenvalue splits near the minimum.
/// Reference: Req: SSS-AB13ED, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ham_sq_eigs(a: MatRef<'_, f64>, sigma: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = a.nrows();
    let mut aa = a.to_owned();
    let mut qg = Mat::<f64>::zeros(n, n + 1);
    for i in 0..n {
        qg[(i, i)] = sigma;
        qg[(i, i + 1)] = -sigma;
    }
    mb04zd(Compu::None, aa.as_mut(), qg.as_mut(), Mat::<f64>::zeros(0, 0).as_mut())?;
    let f = Mat::<f64>::from_fn(n, n, |i, j| if i >= j { qg[(i, j)] } else { qg[(j, i)] });
    let g = Mat::<f64>::from_fn(n, n, |i, j| if i <= j { qg[(i, j + 1)] } else { qg[(j, i + 1)] });
    let mut h: Mat<f64> = &g * &f + &aa * &aa;
    for j in 0..n {
        for i in j + 2..n {
            h[(i, j)] = 0.0;
        }
    }
    dgebal_scale(h.as_mut())?;
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let mut z = Mat::<f64>::zeros(n, n);
    dgees(h.as_mut(), z.as_mut(), &mut wr, &mut wi)
        .map_err(|_| Error::Computation { info: 1, reason: "the QR algorithm did not converge" })?;
    Ok((wr, wi))
}

/// Purpose: bounds `(low, high)` on beta(A), the 2-norm distance from `a` to the
/// nearest complex matrix with an imaginary-axis eigenvalue, with
/// `(1+tol) low >= high` or `low = 0, high ~ sqrt(eps) ||A||_F`.
/// Rationale: Byers' bisection with Van Loan's square-reduced eigenvalues, as in the Fortran.
/// Assumptions: `a` is square; `tol < sqrt(eps)` is replaced by `sqrt(eps)` (9 recommended).
/// Reference: Req: SSS-AB13ED, plans/20261218_173616_complete-slicot-port.md
pub fn ab13ed(a: MatRef<'_, f64>, tol: f64) -> Result<(f64, f64)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let mut low = 0.0;
    if n == 0 {
        return Ok((0.0, 0.0));
    }
    let sfmn = dlamch(Mach::SafeMin);
    let seps = dlamch(Mach::Eps).sqrt();
    let tau = 1.0 + tol.max(seps);
    let anrm = dlange(Norm::Frobenius, a);
    let tol1 = seps * anrm;
    let tol2 = tol1 * (2 * n) as f64;
    let mut high = anrm;
    while high > tau * tol1.max(low) {
        let sigma = high.sqrt() * tol1.max(low).sqrt();
        let (wr, wi) = ham_sq_eigs(a, sigma)?;
        let rneg = (0..n).any(|i| {
            let mut t = wi[i].abs();
            if tol1 > sfmn {
                t /= tol1;
            }
            wr[i] < 0.0 && t <= tol2
        });
        if rneg {
            high = sigma;
        } else {
            low = sigma;
        }
    }
    Ok((low, high))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_stable() {
        // beta(diag(-1,-2)) = 1.
        let a = mat![[-1.0, 0.0], [0.0, -2.0]];
        let (lo, hi) = ab13ed(a.as_ref(), 1e-6).unwrap();
        assert!(lo <= 1.0 + 1e-6 && hi >= 1.0 - 1e-6 && hi <= lo * (1.0 + 1e-6) + 1e-12, "{lo} {hi}");
        assert_eq!(ab13ed(Mat::<f64>::zeros(0, 0).as_ref(), 9.0).unwrap(), (0.0, 0.0));
    }
}
