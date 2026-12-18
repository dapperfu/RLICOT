//! FB01RD: one recursion of the time-invariant square root covariance Kalman filter, observer Hessenberg form (SSS-FB01RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlange::Norm;
use crate::la::level3::dtrmm;
use crate::m::mb02::mb02od;
use crate::m::mb04::{mb04jd, mb04ld};
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// FB01RD: combined measurement and time update with `(A, C)` in lower
/// observer Hessenberg form: only `c[(i, j)]` with `j <= i` and `a[(i, j)]`
/// with `j <= i + P` are referenced.
///
/// `s` (N-by-N, lower triangle read) holds `S(i-1)` and returns `S(i)`;
/// `r` (P-by-P, lower triangle read) holds `R(i)^1/2` and returns
/// `RINOV(i)^1/2`. `q` is the lower triangular `Q(i)^1/2` or `None` when `b`
/// already holds `B Q^1/2` (MULTBQ = 'P'). On exit `k` (N-by-P) holds `K(i)`
/// when `jobk` is true, else `AK(i)`. Returns the reciprocal 1-norm condition
/// estimate of `RINOV^1/2` when `jobk` (`None` otherwise); `tol <= 0` selects
/// `P*P*EPS`.
///
/// Errors: INFO = 1 when `jobk` and `RINOV^1/2` is numerically singular;
/// `s`, `r` and `k` (= AK) have then been computed.
///
/// Purpose: Square root covariance filter step exploiting the Hessenberg structure.
/// Rationale: The unreferenced parts are masked to zero so plain triangular products give the structured pre-array; MB04LD (lower) and MB04JD triangularize it as in the Fortran.
/// Reference: Req: SSS-FB01RD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn fb01rd(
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
    let mut cs = Mat::from_fn(p, n, |i, j| if j <= i { c[(i, j)] } else { 0.0 });
    let mut as_ = Mat::from_fn(n, n, |i, j| if j <= i + p { a[(i, j)] } else { 0.0 });
    dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, s.as_ref(), cs.as_mut());
    dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, s.as_ref(), as_.as_mut());
    // Step 1: annihilate C*S (lower trapezoidal).
    mb04ld(Part::Lower, r.as_mut(), cs.as_mut(), as_.as_mut(), k.as_mut())?;
    // Step 2: LQ of [B*Q  A*S]; its upper-right triangle of order N-P-1 is zero.
    let mut w = Mat::<f64>::zeros(n, m + n);
    w.as_mut().subcols_mut(0, m).copy_from(b);
    if let Some(q) = q {
        dtrmm(Side::Right, Uplo::Lower, Trans::No, Diag::NonUnit, 1.0, q, w.as_mut().subcols_mut(0, m));
    }
    w.as_mut().subcols_mut(m, n).copy_from(&as_);
    let mut empty = Mat::<f64>::zeros(0, m + n);
    mb04jd(n.saturating_sub(p + 1), w.as_mut(), empty.as_mut())?;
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
        // n = 3, p = 1: A has one superdiagonal, C = [c 0 0].
        let a = mat![[0.9, 0.2, 0.0], [0.1, 0.8, 0.3], [0.4, -0.2, 0.5]];
        let b = mat![[1.0], [0.5], [-0.3]];
        let c = mat![[1.5, 0.0, 0.0]];
        let mut s = mat![[1.0, 0.0, 0.0], [0.3, 0.7, 0.0], [0.1, -0.2, 0.6]];
        let pm: Mat<f64> = &s * s.transpose();
        let mut r = mat![[0.5]];
        let mut k = Mat::<f64>::zeros(3, 1);
        fb01rd(true, s.as_mut(), a.as_ref(), b.as_ref(), Some(mat![[2.0]].as_ref()), c.as_ref(), r.as_mut(), k.as_mut(), 0.0).unwrap();
        let rin = (&c * &pm * c.transpose())[(0, 0)] + 0.25;
        assert!((r[(0, 0)].powi(2) - rin).abs() < 1e-13);
        let pc: Mat<f64> = &pm * c.transpose();
        let pn: Mat<f64> = &a * (&pm - &pc * pc.transpose() * (1.0 / rin)) * a.transpose() + &b * b.transpose() * 4.0;
        let ss: Mat<f64> = Mat::from_fn(3, 3, |i, j| if i >= j { s[(i, j)] } else { 0.0 });
        let got: Mat<f64> = &ss * ss.transpose();
        let kk: Mat<f64> = &a * &pc * (1.0 / rin);
        for i in 0..3 {
            assert!((k[(i, 0)] - kk[(i, 0)]).abs() < 1e-13);
            for j in 0..3 {
                assert!((got[(i, j)] - pn[(i, j)]).abs() < 1e-13);
            }
        }
    }
}
