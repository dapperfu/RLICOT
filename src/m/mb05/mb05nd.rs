//! MB05ND: matrix exponential exp(A*delta) and its integral by a Pade approximation (SSS-MB05ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dgesv::dgesv;
use faer::{Mat, MatRef};

/// MB05ND: return `(ex, exint)` with `ex` = F(delta) = exp(A*delta) and
/// `exint` = H(delta) = integral of F(s) ds over [0, delta]. `tol` selects the
/// Pade order (sqrt(eps) is reasonable). `a` is not referenced when
/// `delta == 0` but must still be square (its order gives N).
/// Errors: `Computation { info: i }` when the Pade denominator is exactly
/// singular at (i,i); `Computation { info: n + 1 }` when delta*||A||_F is too large.
///
/// Purpose: Port of SLICOT MB05ND.
/// Rationale: Scaling and squaring of the Pade approximant of H, as in the Fortran.
/// Reference: Req: SSS-MB05ND, plans/20261218_173616_complete-slicot-port.md
pub fn mb05nd(delta: f64, a: MatRef<'_, f64>, tol: f64) -> Result<(Mat<f64>, Mat<f64>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let mut ex = Mat::<f64>::zeros(n, n);
    let mut exint = Mat::<f64>::zeros(n, n);
    if n == 0 {
        return Ok((ex, exint));
    }
    if delta == 0.0 {
        return Ok((Mat::identity(n, n), exint));
    }
    if n == 1 {
        let a11 = a[(0, 0)];
        ex[(0, 0)] = (delta * a11).exp();
        exint[(0, 0)] = if a11 == 0.0 { delta } else { (1.0 / a11) * ex[(0, 0)] - 1.0 / a11 };
        return Ok((ex, exint));
    }
    let eps = PRECISION;
    let small = SAFE_MIN / eps;
    let mut fnorm = delta * a.norm_l2();
    if fnorm > (1.0 / small).sqrt() {
        return Err(Error::Computation {
            info: n as i32 + 1,
            reason: "delta*||A|| is too large for meaningful computation",
        });
    }
    let mut jscal = 0;
    let mut delsc = delta;
    while fnorm >= 0.5 {
        jscal += 1;
        delsc *= 0.5;
        fnorm *= 0.5;
    }
    // Order of the Pade approximation for relative error TOL.
    let fnorm2 = fnorm * fnorm;
    let mut iq: usize = 1;
    let mut qmax = fnorm / 3.0;
    let mut err = delta / delsc * fnorm2 * fnorm2 / 4.8;
    while err > tol * ((2 * iq + 3) as f64 - fnorm) / 1.64 {
        iq += 1;
        qmax = qmax * (iq + 1) as f64 * fnorm / (2 * iq * (2 * iq + 1)) as f64;
        if qmax < eps {
            break;
        }
        err = err * fnorm2 * (2 * iq + 5) as f64 / ((2 * iq + 3).pow(2) * (2 * iq + 4)) as f64;
    }
    // Numerator in EXINT, denominator in EX, powers of A*DELSC in W.
    let i2iq1 = 2 * iq + 1;
    let mut coeffd = -(iq as f64) / i2iq1 as f64;
    let mut coeffn = 0.5 / i2iq1 as f64;
    let mut w = Mat::from_fn(n, n, |i, j| delsc * a[(i, j)]);
    for j in 0..n {
        for i in 0..n {
            exint[(i, j)] = coeffn * w[(i, j)];
            ex[(i, j)] = coeffd * w[(i, j)];
        }
        exint[(j, j)] += 1.0;
        ex[(j, j)] += 1.0;
    }
    for kk in 2..=iq {
        coeffd = -coeffd * (iq + 1 - kk) as f64 / (kk * (i2iq1 + 1 - kk)) as f64;
        coeffn = if kk % 2 == 0 { coeffd / (kk + 1) as f64 } else { -coeffd / (i2iq1 - kk) as f64 };
        w = (a * &w) * delsc;
        exint += &w * coeffn;
        ex += &w * coeffd;
    }
    dgesv(ex.as_mut(), exint.as_mut())?;
    exint *= delsc;
    let mut ex = &exint * a + Mat::<f64>::identity(n, n);
    // Undo the scaling: H(2t) = H(t) (F(t) + I), F(2t) = F(t)^2.
    for _ in 0..jscal {
        exint = &exint * &ex + &exint;
        ex = &ex * &ex;
    }
    Ok((ex, exint))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_and_trivial() {
        let a = mat![[1.0, 0.0], [0.0, -2.0]];
        let (ex, h) = mb05nd(0.5, a.as_ref(), 1e-12).unwrap();
        assert!((ex[(0, 0)] - 0.5f64.exp()).abs() < 1e-10);
        assert!((ex[(1, 1)] - (-1.0f64).exp()).abs() < 1e-10);
        assert!((h[(0, 0)] - (0.5f64.exp() - 1.0)).abs() < 1e-10);
        assert!((h[(1, 1)] - (1.0 - (-1.0f64).exp()) / 2.0).abs() < 1e-10);
        assert!(ex[(0, 1)].abs() < 1e-14);
        let (ex, h) = mb05nd(0.0, a.as_ref(), 1e-8).unwrap();
        assert_eq!(ex, Mat::<f64>::identity(2, 2));
        assert_eq!(h, Mat::<f64>::zeros(2, 2));
        let (ex, h) = mb05nd(2.0, mat![[0.0]].as_ref(), 1e-8).unwrap();
        assert_eq!((ex[(0, 0)], h[(0, 0)]), (1.0, 2.0));
    }

    #[test]
    fn nilpotent_and_overflow() {
        let a = mat![[0.0, 1.0], [0.0, 0.0]];
        let (ex, h) = mb05nd(3.0, a.as_ref(), 1e-10).unwrap();
        assert!((ex[(0, 1)] - 3.0).abs() < 1e-12 && (h[(0, 1)] - 4.5).abs() < 1e-12);
        let big = mat![[1e300, 0.0], [0.0, 1.0]];
        assert!(matches!(mb05nd(1.0, big.as_ref(), 1e-8), Err(Error::Computation { info: 3, .. })));
    }
}
