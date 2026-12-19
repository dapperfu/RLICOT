//! AB13CD: H-infinity norm of a continuous-time stable system (SSS-AB13CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgees::dgees;
use crate::la::dgesv::dgesv;
use crate::la::dgesvd::dgesvd_values;
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::level3::{dgemm, dsyrk};
use crate::m::ma02::ma02ed;
use crate::m::mb01::mb01rx;
use crate::types::{Side, Trans, Uplo};
use faer::{c64, Mat, MatRef};

const MAXIT: usize = 10;
const HUGE: f64 = 1.0e30;

/// Largest singular value of a real matrix (0 for an empty one); INFO = 4 on failure.
fn smax(x: MatRef<'_, f64>) -> Result<f64> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Ok(0.0);
    }
    let s = dgesvd_values(x).ok_or(Error::Computation { info: 4, reason: "singular value computation failed" })?;
    Ok(s[0])
}

/// Largest singular value of `G(j*omega) = C inv(j*omega*I - A) B + D`.
/// INFO = 1 when `j*omega*I - A` is exactly singular, INFO = 4 when the SVD fails.
fn gain(a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>, omega: f64) -> Result<f64> {
    let n = a.nrows();
    let w = Mat::<c64>::from_fn(n, n, |i, j| {
        let v = c64::new(-a[(i, j)], 0.0);
        if i == j { v + c64::new(0.0, omega) } else { v }
    });
    let lu = w.partial_piv_lu();
    if (0..n).any(|i| lu.U()[(i, i)] == c64::new(0.0, 0.0)) {
        return Err(Error::Computation { info: 1, reason: "the system is unstable" });
    }
    let bc = Mat::<c64>::from_fn(n, b.ncols(), |i, j| c64::new(b[(i, j)], 0.0));
    let x = faer::linalg::solvers::Solve::solve(&lu, &bc);
    let cc = Mat::<c64>::from_fn(c.nrows(), n, |i, j| c64::new(c[(i, j)], 0.0));
    let mut g = Mat::<c64>::from_fn(d.nrows(), d.ncols(), |i, j| c64::new(d[(i, j)], 0.0));
    faer::linalg::matmul::matmul(g.as_mut(), faer::Accum::Add, cc.as_ref(), x.as_ref(), c64::new(1.0, 0.0), faer::Par::Seq);
    let s = g
        .singular_values()
        .map_err(|_| Error::Computation { info: 4, reason: "singular value computation failed" })?;
    Ok(s[0])
}

/// AB13CD: H-infinity norm of the continuous-time stable system
/// `G(s) = C inv(sI - A) B + D` by the Bruinsma-Steinbuch iteration.
/// Returns `(hnorm, fpeak)`: the peak gain and the frequency where it occurs
/// (`fpeak = 1e30` stands for infinity, as in the Fortran DWORK(2)).
/// With `m == 0` or `np == 0` the Fortran returns without a value; here `(0, 0)`.
///
/// Purpose: H-infinity norm for robust control analysis.
/// Rationale: Complex solves and singular values use faer (ZGESV/ZGESVD
/// results only enter through the largest singular value); the Hamiltonian
/// eigenvalues come from the ported DGEES so the imaginary-axis eigenvalues
/// are taken in the LAPACK block order.
/// Reference: Req: SSS-AB13CD, plans/20261218_173616_complete-slicot-port.md
///
/// Errors: INFO = 1 unstable system, 2 no convergence for `tol`, 3 eigenvalue
/// failure, 4 singular value failure.
pub fn ab13cd(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<(f64, f64)> {
    let n = a.nrows();
    let m = b.ncols();
    let np = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != np || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 || np == 0 {
        return Ok((0.0, 0.0));
    }
    let mut gammal = smax(d)?;
    let mut fpeak = HUGE;
    if n == 0 {
        return Ok((gammal, 0.0));
    }
    let eig_fail = |_| Error::Computation { info: 3, reason: "eigenvalue computation failed" };
    // Stability check.
    let mut wr = vec![0.0; n];
    let mut wi = vec![0.0; n];
    {
        let mut t = a.to_owned();
        let mut z = Mat::<f64>::zeros(n, n);
        dgees(t.as_mut(), z.as_mut(), &mut wr, &mut wi).map_err(eig_fail)?;
    }
    if wr.iter().any(|&x| x >= 0.0) {
        return Err(Error::Computation { info: 1, reason: "the system is unstable" });
    }
    // G(0) = D - C inv(A) B.
    {
        let mut t = a.to_owned();
        let mut x = b.to_owned();
        dgesv(t.as_mut(), x.as_mut()).map_err(|_| Error::Computation { info: 1, reason: "the system is unstable" })?;
        let mut g0 = d.to_owned();
        dgemm(Trans::No, Trans::No, -1.0, c, x.as_ref(), 1.0, g0.as_mut());
        let s = smax(g0.as_ref())?;
        if gammal < s {
            gammal = s;
            fpeak = 0.0;
        }
    }
    // Initial frequency near the peak.
    let omega = if wi.iter().all(|&x| x == 0.0) {
        wr.iter().fold(wr[0].abs(), |acc, &x| if acc > x.abs() { x.abs() } else { acc })
    } else {
        let (mut ratmax, mut wimax) = (0.0, 0.0);
        for i in 0..n {
            let den = wr[i].hypot(wi[i]);
            let rat = ((wi[i] / wr[i]) / den).abs();
            if ratmax < rat {
                ratmax = rat;
                wimax = den;
            }
        }
        wimax
    };
    let s = gain(a, b, c, d, omega)?;
    if gammal < s {
        gammal = s;
        fpeak = omega;
    }
    // D'C, D'D, DD'.
    let mut dtc = Mat::<f64>::zeros(m, n);
    dgemm(Trans::Yes, Trans::No, 1.0, d, c, 0.0, dtc.as_mut());
    let mut dtd = Mat::<f64>::zeros(m, m);
    dsyrk(Uplo::Upper, Trans::Yes, 1.0, d, 0.0, dtd.as_mut());
    let mut ddt = Mat::<f64>::zeros(np, np);
    dsyrk(Uplo::Upper, Trans::No, 1.0, d, 0.0, ddt.as_mut());
    let noconv = |_| Error::Computation { info: 2, reason: "the tolerance is too small; no convergence" };
    let n2 = 2 * n;
    let mut iter = 0;
    loop {
        iter += 1;
        if iter > MAXIT {
            return Err(Error::Computation { info: 2, reason: "the tolerance is too small; no convergence" });
        }
        let gamma = (1.0 + 2.0 * tol) * gammal;
        let g2 = gamma * gamma;
        // R = gamma^2 I - D'D (upper), inv(R) D'C and inv(R) B'.
        let mut r = Mat::<f64>::from_fn(m, m, |i, j| if i < j { -dtd[(i, j)] } else if i == j { g2 - dtd[(i, i)] } else { 0.0 });
        dpotrf(Uplo::Upper, r.as_mut()).map_err(noconv)?;
        let mut rdc = dtc.clone();
        dpotrs(Uplo::Upper, r.as_ref(), rdc.as_mut());
        let mut rbt = b.transpose().to_owned();
        dpotrs(Uplo::Upper, r.as_ref(), rbt.as_mut());
        // S = gamma^2 I - DD' (upper), inv(S) C.
        let mut sm = Mat::<f64>::from_fn(np, np, |i, j| if i < j { -ddt[(i, j)] } else if i == j { g2 - ddt[(i, i)] } else { 0.0 });
        dpotrf(Uplo::Upper, sm.as_mut()).map_err(noconv)?;
        let mut sc = c.to_owned();
        dpotrs(Uplo::Upper, sm.as_ref(), sc.as_mut());
        // Hamiltonian [H11 H12; H21 -H11'].
        let mut h = Mat::<f64>::zeros(n2, n2);
        h.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
        dgemm(Trans::No, Trans::No, 1.0, b, rdc.as_ref(), 1.0, h.as_mut().submatrix_mut(0, 0, n, n));
        mb01rx(Side::Left, Uplo::Upper, Trans::Yes, 0.0, -gamma, h.as_mut().submatrix_mut(n, 0, n, n), c, sc.as_ref())?;
        ma02ed(Uplo::Upper, h.as_mut().submatrix_mut(n, 0, n, n))?;
        mb01rx(Side::Left, Uplo::Upper, Trans::No, 0.0, gamma, h.as_mut().submatrix_mut(0, n, n, n), b, rbt.as_ref())?;
        ma02ed(Uplo::Upper, h.as_mut().submatrix_mut(0, n, n, n))?;
        for j in 0..n {
            for i in 0..n {
                h[(n + i, n + j)] = -h[(j, i)];
            }
        }
        let mut hr = vec![0.0; n2];
        let mut hi = vec![0.0; n2];
        let mut z = Mat::<f64>::zeros(n2, n2);
        dgees(h.as_mut(), z.as_mut(), &mut hr, &mut hi).map_err(eig_fail)?;
        // Eigenvalues on the imaginary axis (SB02CX), in the order DGEES with
        // sorting would place them: selected blocks first, original block order.
        let stol = 100.0 * EPS;
        let mut sel = Vec::new();
        for i in 0..n2 {
            if hr[i].abs() < stol {
                sel.push(hi[i]);
            }
        }
        if sel.is_empty() {
            return Ok(((gammal + gamma) / 2.0, fpeak));
        }
        let mut w: Vec<f64> = sel.iter().step_by(2).take(sel.len() / 2).copied().collect();
        if w.len() >= 2 {
            w.sort_by(|x, y| x.partial_cmp(y).unwrap());
            for l in 0..w.len() - 1 {
                let om = (w[l] + w[l + 1]) / 2.0;
                let s = gain(a, b, c, d, om)?;
                if gammal < s {
                    gammal = s;
                    fpeak = om;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn first_order_lowpass() {
        // G(s) = 1/(s+1): norm 1 at omega = 0.
        let a = mat![[-1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let d = mat![[0.0]];
        let (h, f) = ab13cd(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1e-9).unwrap();
        assert!((h - 1.0).abs() < 1e-8);
        assert_eq!(f, 0.0);
    }

    #[test]
    fn resonant_peak() {
        // G(s) = 1/(s^2 + 0.2 s + 1): peak 1/(2 z sqrt(1-z^2)), z = 0.1.
        let a = mat![[0.0, 1.0], [-1.0, -0.2]];
        let b = mat![[0.0], [1.0]];
        let c = mat![[1.0, 0.0]];
        let d = mat![[0.0]];
        let (h, f) = ab13cd(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1e-10).unwrap();
        let z: f64 = 0.1;
        assert!((h - 1.0 / (2.0 * z * (1.0 - z * z).sqrt())).abs() < 1e-6);
        assert!((f - (1.0 - 2.0 * z * z).sqrt()).abs() < 1e-3);
    }

    #[test]
    fn unstable_and_static() {
        let a = mat![[1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let d = mat![[0.0]];
        let e = ab13cd(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1e-9).unwrap_err();
        assert!(matches!(e, Error::Computation { info: 1, .. }));
        let e0 = Mat::<f64>::zeros(0, 0);
        let b0 = Mat::<f64>::zeros(0, 2);
        let c0 = Mat::<f64>::zeros(1, 0);
        let d0 = mat![[3.0, 4.0]];
        let (h, f) = ab13cd(e0.as_ref(), b0.as_ref(), c0.as_ref(), d0.as_ref(), 1e-9).unwrap();
        assert!((h - 5.0).abs() < 1e-12 && f == 0.0);
    }
}
