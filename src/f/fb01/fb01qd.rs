//! FB01QD: one recursion of the time-varying square root covariance Kalman filter, dense matrices (SSS-FB01QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgelq2::dgelq2;
use crate::la::dlange::Norm;
use crate::la::level3::dtrmm;
use crate::m::mb02::mb02od;
use crate::m::mb04::mb04ld;
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// FB01QD: combined measurement and time update.
///
/// `s` (N-by-N, lower triangle read) holds `S(i-1)` and returns `S(i)`;
/// `r` (P-by-P, lower triangle read) holds `R(i)^1/2` and returns
/// `RINOV(i)^1/2`; the strict upper parts are not referenced. `q` is the
/// lower triangular `Q(i)^1/2` (MULTBQ = 'N') or `None` when `b` already
/// holds `B Q^1/2` (MULTBQ = 'P'). On exit `k` (N-by-P) holds the gain
/// `K(i)` when `jobk` is true, else `AK(i) = A P C' RINOV'^-1/2`.
/// Returns the reciprocal 1-norm condition estimate of `RINOV^1/2` when
/// `jobk` is true (`None` otherwise). `tol <= 0` selects `P*P*EPS`.
///
/// Errors: INFO = 1 when `jobk` and `RINOV^1/2` is numerically singular;
/// `s`, `r` and `k` (= AK) have then been computed.
///
/// Purpose: Square root covariance filter step (dense).
/// Rationale: The pre-array is triangularized by MB04LD then an LQ factorization as in the Fortran; DGELQ2 replaces the blocked DGELQF, same output form.
/// Reference: Req: SSS-FB01QD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn fb01qd(
    jobk: bool,
    mut s: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: Option<MatRef<'_, f64>>,
    c: MatRef<'_, f64>,
    mut r: MatMut<'_, f64>,
    mut k: MatMut<'_, f64>,
    tol: f64,
) -> Result<Option<f64>> {
    let n = s.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if a.nrows() != n || a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if let Some(q) = q {
        if q.nrows() != m || q.ncols() != m {
            return Err(Error::IllegalArgument("Q"));
        }
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if r.nrows() != p || r.ncols() != p {
        return Err(Error::IllegalArgument("R"));
    }
    if k.nrows() != n || k.ncols() != p {
        return Err(Error::IllegalArgument("K"));
    }
    if n == 0 {
        return Ok(if jobk { Some(1.0) } else { None });
    }
    // Pre-array blocks A*S and C*S.
    let mut as_ = a.to_owned();
    let mut cs = c.to_owned();
    dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, s.as_ref(), as_.as_mut());
    dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, s.as_ref(), cs.as_mut());
    // Step 1: annihilate C*S.
    mb04ld(Part::Full, r.as_mut(), cs.as_mut(), as_.as_mut(), k.as_mut())?;
    // Step 2: LQ of [A*S  B*Q].
    let mut w = Mat::<f64>::zeros(n, n + m);
    w.as_mut().subcols_mut(0, n).copy_from(&as_);
    w.as_mut().subcols_mut(n, m).copy_from(b);
    if let Some(q) = q {
        dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, q, w.as_mut().subcols_mut(n, m));
    }
    let mut tau = vec![0.0; n];
    dgelq2(w.as_mut(), &mut tau);
    for j in 0..n {
        for i in j..n {
            s[(i, j)] = w[(i, j)];
        }
    }
    if !jobk {
        return Ok(None);
    }
    match mb02od(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, Norm::One, 1.0, r.as_ref(), k.as_mut(), tol) {
        Ok(rc) => Ok(Some(rc)),
        Err(Error::Computation { .. }) => Err(Error::Computation { info: 1, reason: "RINOV^1/2 is numerically singular" }),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn covariance_identities() {
        // S S' after the update equals A (P - P C' RINOV^-1 C P) A' + B Q Q' B'.
        let a = mat![[0.9, 0.2], [0.1, 0.8]];
        let b = mat![[1.0], [0.5]];
        let c = mat![[1.0, 2.0]];
        let mut s = mat![[1.0, 0.0], [0.3, 0.7]];
        let pm: Mat<f64> = &s * s.transpose();
        let mut r = mat![[0.5]];
        let mut k = Mat::<f64>::zeros(2, 1);
        let rc = fb01qd(true, s.as_mut(), a.as_ref(), b.as_ref(), Some(mat![[2.0]].as_ref()), c.as_ref(), r.as_mut(), k.as_mut(), 0.0).unwrap();
        assert!(rc.unwrap() > 0.0);
        let rin = (&c * &pm * c.transpose())[(0, 0)] + 0.25;
        assert!((r[(0, 0)].powi(2) - rin).abs() < 1e-13);
        let pc: Mat<f64> = &pm * c.transpose();
        let pn: Mat<f64> = &a * (&pm - &pc * pc.transpose() * (1.0 / rin)) * a.transpose() + &b * b.transpose() * 4.0;
        let ss: Mat<f64> = Mat::from_fn(2, 2, |i, j| if i >= j { s[(i, j)] } else { 0.0 });
        let got: Mat<f64> = &ss * ss.transpose();
        let kk: Mat<f64> = &a * &pc * (1.0 / rin);
        for i in 0..2 {
            assert!((k[(i, 0)] - kk[(i, 0)]).abs() < 1e-13);
            for j in 0..2 {
                assert!((got[(i, j)] - pn[(i, j)]).abs() < 1e-13);
            }
        }
    }
}
