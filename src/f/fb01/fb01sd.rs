//! FB01SD: one recursion of the time-varying square root information Kalman filter, dense matrices (SSS-FB01SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlange::Norm;
use crate::la::dormqr::dormqr;
use crate::la::level3::{dgemm, dtrmm};
use crate::m::mb02::mb02od;
use crate::m::mb04::mb04kd;
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// How `b` is passed to FB01SD (Fortran MULTAB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultAb {
    /// `b` holds `B(i)`; the routine forms `A(i)^-1 B(i)` (MULTAB = 'N').
    Separate,
    /// `b` already holds the product `A(i)^-1 B(i)` (MULTAB = 'P').
    Product,
}

/// FB01SD: combined measurement and time update of the square root
/// information filter.
///
/// `sinv` (N-by-N, upper triangle read) holds `S(i)^-1` and returns
/// `S(i+1)^-1`; `qinv` (M-by-M, upper triangle read) holds `Q(i)^-1/2` and
/// returns `QINOV(i)^-1/2`; strict lower parts are not referenced. `rinv` is
/// the upper triangular `R(i+1)^-1/2`, or `None` when `c` already holds
/// `R^-1/2 C` (MULTRC = 'P'). `x` (N) holds `X(i)` and returns `X(i+1)` when
/// `jobx`, else `S(i+1)^-1 X(i+1)`. `rinvy` (P) is `R^-1/2 Y(i+1)`, `z` (M)
/// the process noise mean, and `e` (P) returns the estimated error.
/// Returns the reciprocal 1-norm condition estimate of `S(i+1)^-1` when
/// `jobx` (`None` otherwise); `tol <= 0` selects `N*N*EPS`.
///
/// Errors: INFO = 1 when `jobx` and `S(i+1)^-1` is numerically singular;
/// `sinv`, `qinv`, `e` and `x` (= `S^-1 X`) have then been computed.
///
/// Purpose: Square root information filter step (dense).
/// Rationale: MB04KD annihilates `S^-1 A^-1 B`, its reflectors are applied to the right-hand column, then a QR of the first block column follows, as in the Fortran.
/// Reference: Req: SSS-FB01SD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn fb01sd(
    jobx: bool,
    multab: MultAb,
    mut sinv: MatMut<'_, f64>,
    ainv: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    rinv: Option<MatRef<'_, f64>>,
    c: MatRef<'_, f64>,
    mut qinv: MatMut<'_, f64>,
    x: &mut [f64],
    rinvy: &[f64],
    z: &[f64],
    e: &mut [f64],
    tol: f64,
) -> Result<Option<f64>> {
    let n = sinv.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if sinv.ncols() != n {
        return Err(Error::IllegalArgument("SINV"));
    }
    if ainv.nrows() != n || ainv.ncols() != n {
        return Err(Error::IllegalArgument("AINV"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if let Some(r) = rinv {
        if r.nrows() != p || r.ncols() != p {
            return Err(Error::IllegalArgument("RINV"));
        }
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if qinv.nrows() != m || qinv.ncols() != m {
        return Err(Error::IllegalArgument("QINV"));
    }
    if x.len() != n {
        return Err(Error::IllegalArgument("X"));
    }
    if rinvy.len() != p || e.len() != p {
        return Err(Error::IllegalArgument("RINVY"));
    }
    if z.len() != m {
        return Err(Error::IllegalArgument("Z"));
    }
    if n.max(p) == 0 {
        return Ok(if jobx { Some(1.0) } else { None });
    }
    // Pre-array blocks S^-1 A^-1 and S^-1 A^-1 B.
    let mut sa = ainv.to_owned();
    let mut sab = Mat::<f64>::zeros(n, m);
    match multab {
        MultAb::Product => sab.copy_from(b),
        MultAb::Separate => dgemm(Trans::No, Trans::No, 1.0, ainv, b, 0.0, sab.as_mut()),
    }
    dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, sinv.as_ref(), sa.as_mut());
    dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, sinv.as_ref(), sab.as_mut());
    // Q^-1/2 Z and S^-1 X (upper triangular products).
    let qz: Vec<f64> = (0..m).map(|i| (i..m).map(|j| qinv[(i, j)] * z[j]).sum()).collect();
    let sx: Vec<f64> = (0..n).map(|i| (i..n).map(|j| sinv[(i, j)] * x[j]).sum()).collect();
    x.copy_from_slice(&sx);
    // Step 1: annihilate S^-1 A^-1 B.
    let mut cdum = Mat::<f64>::zeros(m, n);
    let tau = mb04kd(Part::Full, qinv.as_mut(), sab.as_mut(), sa.as_mut(), cdum.as_mut())?;
    if n == 0 {
        e.copy_from_slice(rinvy);
        return Ok(if jobx { Some(1.0) } else { None });
    }
    for i in 0..m {
        let v = sab.col(i);
        let d: f64 = (0..n).map(|k| v[k] * x[k]).sum();
        let f = -tau[i] * (qz[i] + d);
        for k in 0..n {
            x[k] += f * v[k];
        }
    }
    // Step 2: QR of [S^-1 A^-1; R^-1/2 C], applied to [S^-1 X; R^-1/2 Y].
    let np = n + p;
    let mut w = Mat::<f64>::zeros(np, n);
    w.as_mut().subrows_mut(0, n).copy_from(&sa);
    w.as_mut().subrows_mut(n, p).copy_from(c);
    if let Some(r) = rinv {
        dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, r, w.as_mut().subrows_mut(n, p));
    }
    let mut rhs = Mat::from_fn(np, 1, |i, _| if i < n { x[i] } else { rinvy[i - n] });
    let tq = dgeqrf(w.as_mut());
    dormqr(Side::Left, Trans::Yes, w.as_ref(), &tq, rhs.as_mut());
    for j in 0..n {
        for i in 0..=j {
            sinv[(i, j)] = w[(i, j)];
        }
    }
    for i in 0..n {
        x[i] = rhs[(i, 0)];
    }
    for i in 0..p {
        e[i] = rhs[(n + i, 0)];
    }
    if !jobx {
        return Ok(None);
    }
    let mut xm = Mat::from_fn(n, 1, |i, _| x[i]);
    match mb02od(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, Norm::One, 1.0, sinv.as_ref(), xm.as_mut(), tol) {
        Ok(rc) => {
            for i in 0..n {
                x[i] = xm[(i, 0)];
            }
            Ok(Some(rc))
        }
        Err(Error::Computation { .. }) => Err(Error::Computation { info: 1, reason: "SINV is numerically singular" }),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_information_filter() {
        // n = m = p = 1, A = 1/a, B = b. Information form: P(i+1|i) = a^2 s^2 + b^2 q,
        // with s = 1/sinv, q = 1/qinv^2; then measurement with C = c, R = 1/rinv^2.
        let (a, bb, c, sinv0, qinv0, rinv, x0, y, z) = (2.0, 0.5, 1.5, 0.8, 2.0, 1.25, 0.3, 0.7, 0.1);
        let mut sinv = mat![[sinv0]];
        let mut qinv = mat![[qinv0]];
        let mut x = [x0];
        let mut e = [0.0];
        let rc = fb01sd(true, MultAb::Separate, sinv.as_mut(), mat![[1.0 / a]].as_ref(), mat![[bb]].as_ref(), Some(mat![[rinv]].as_ref()), mat![[c]].as_ref(), qinv.as_mut(), &mut x, &[rinv * y], &[z], &mut e, 0.0).unwrap();
        assert_eq!(rc, Some(1.0));
        let pp = a * a / (sinv0 * sinv0) + bb * bb / (qinv0 * qinv0);
        // The pre-array encodes S^-1 A^-1 (x(i+1) + B w) = S^-1 x(i), i.e. x(i+1) = A x(i) - B z.
        let xp = a * x0 - bb * z;
        let r = 1.0 / (rinv * rinv);
        let pf = 1.0 / (1.0 / pp + c * c / r);
        let xf = xp + pf * c / r * (y - c * xp);
        assert!((sinv[(0, 0)].powi(2) - 1.0 / pf).abs() < 1e-13);
        assert!((x[0] - xf).abs() < 1e-13);
    }
}
