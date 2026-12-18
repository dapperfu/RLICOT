//! FB01VD: one recursion of the conventional Kalman filter (SSS-FB01VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlansy::{dlansy, Norm};
use crate::la::dpotrf::dpotrf;
use crate::la::dtrcon::dpocon;
use crate::la::level3::triangle;
use crate::types::{Diag, Uplo};
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Mat, MatMut, MatRef, Par};

/// Full symmetric matrix from the upper triangle of `a`.
fn sym_upper(a: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| if i <= j { a[(i, j)] } else { a[(j, i)] })
}

/// FB01VD: one Kalman filter update.
///
/// On entry `p` holds `P(i|i-1)` (upper triangle read), `r` holds `R(i)`
/// (upper triangle read). On success `p` holds the upper triangle of
/// `P(i+1|i) = A (P - K C P) A^T + B Q B^T` (strict lower part not set), `r`
/// holds the upper Cholesky factor of `RINOV = C P C^T + R` (strict lower
/// part zeroed), `k` holds the gain `K = P C^T RINOV^-1`, and the reciprocal
/// 1-norm condition number of `RINOV` is returned. Only the upper triangle of
/// `q` is read. `tol <= 0` selects `L*L*EPS`.
///
/// Errors: INFO = k (1 <= k <= L) when RINOV is not positive definite, and
/// INFO = L+1 when its reciprocal condition number is below the tolerance;
/// in both cases `k` holds `P C^T` and `p` is unchanged.
///
/// Purpose: Kalman filter recursion step.
/// Rationale: Products are formed on full symmetric copies instead of the Fortran workspace reuse; the results are the same.
/// Constraints: Condition number is exact rather than the DPOCON estimate.
/// Reference: Req: SSS-FB01VD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn fb01vd(
    mut p: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    mut r: MatMut<'_, f64>,
    mut k: MatMut<'_, f64>,
    tol: f64,
) -> Result<f64> {
    let n = p.nrows();
    let m = b.ncols();
    let l = c.nrows();
    if p.ncols() != n {
        return Err(Error::IllegalArgument("P"));
    }
    if a.nrows() != n || a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if q.nrows() != m || q.ncols() != m {
        return Err(Error::IllegalArgument("Q"));
    }
    if r.nrows() != l || r.ncols() != l {
        return Err(Error::IllegalArgument("R"));
    }
    if k.nrows() != n || k.ncols() != l {
        return Err(Error::IllegalArgument("K"));
    }
    if n.max(l) == 0 {
        return Ok(1.0);
    }
    let ps = sym_upper(p.as_ref());
    let cp: Mat<f64> = c * &ps;
    let rin: Mat<f64> = &cp * c.transpose();
    for j in 0..l {
        for i in 0..=j {
            r[(i, j)] += rin[(i, j)];
        }
    }
    k.copy_from(cp.transpose());
    let rnorm = dlansy(Norm::One, Uplo::Upper, r.as_ref());
    let toldef = if tol > 0.0 { tol } else { (l * l) as f64 * f64::EPSILON };
    dpotrf(Uplo::Upper, r.as_mut())?;
    let rcond = dpocon(Uplo::Upper, r.as_ref(), rnorm);
    if rcond < toldef {
        return Err(Error::Computation { info: l as i32 + 1, reason: "RINOV is numerically singular" });
    }
    for j in 0..l {
        for i in j + 1..l {
            r[(i, j)] = 0.0;
        }
    }
    // K^T = U^-1 U^-T (C P)
    let u = triangle(Uplo::Upper, Diag::NonUnit, r.as_ref());
    let mut kt = cp.clone();
    solve_lower_triangular_in_place(u.transpose(), kt.as_mut(), Par::Seq);
    solve_upper_triangular_in_place(u.as_ref(), kt.as_mut(), Par::Seq);
    k.copy_from(kt.transpose());
    let pm: Mat<f64> = &ps - kt.transpose() * &cp;
    let qs = sym_upper(q);
    let pn: Mat<f64> = a * &pm * a.transpose() + b * &qs * b.transpose();
    for j in 0..n {
        for i in 0..=j {
            p[(i, j)] = pn[(i, j)];
        }
    }
    Ok(rcond)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_update() {
        // n = l = m = 1: rinov = c^2 p + r, k = p c / rinov.
        let mut p = mat![[2.0]];
        let mut r = mat![[1.0]];
        let mut k = Mat::<f64>::zeros(1, 1);
        let rc = fb01vd(p.as_mut(), mat![[0.5]].as_ref(), mat![[1.0]].as_ref(), mat![[1.0]].as_ref(), mat![[3.0]].as_ref(), r.as_mut(), k.as_mut(), 0.0).unwrap();
        assert!((rc - 1.0).abs() < 1e-15);
        assert!((r[(0, 0)] - 3f64.sqrt()).abs() < 1e-15);
        assert!((k[(0, 0)] - 2.0 / 3.0).abs() < 1e-15);
        assert!((p[(0, 0)] - (0.25 * (2.0 - 4.0 / 3.0) + 3.0)).abs() < 1e-14);
    }

    #[test]
    fn not_positive_definite() {
        let mut p = mat![[1.0]];
        let mut r = mat![[-5.0]];
        let mut k = Mat::<f64>::zeros(1, 1);
        let e = fb01vd(p.as_mut(), mat![[1.0]].as_ref(), mat![[1.0]].as_ref(), mat![[1.0]].as_ref(), mat![[1.0]].as_ref(), r.as_mut(), k.as_mut(), 0.0);
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
        assert_eq!(p[(0, 0)], 1.0);
        assert_eq!(k[(0, 0)], 1.0);
    }
}
