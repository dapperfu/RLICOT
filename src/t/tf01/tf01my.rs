//! TF01MY: output response of a discrete-time state-space system, outputs as rows (SSS-TF01MY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{Col, ColMut, MatMut, MatRef};

/// TF01MY: compute `y(k) = C x(k) + D u(k)`, `x(k+1) = A x(k) + B u(k)` for
/// `k = 1..ny`. Row `k` of `u` (`ny x m`) holds `u(k)'`, row `k` of `y`
/// (`ny x p`) receives `y(k)'`. On exit `x` holds `x(ny+1)`.
/// When `p == 0` or `ny == 0` nothing is computed and `x` is unchanged.
///
/// Purpose: Port of SLICOT TF01MY.
/// Rationale: The Fortran blocked DGEMM path is a loop-level optimisation; the per-step loop gives the same results.
/// Reference: Req: SSS-TF01MY, plans/20261218_173616_complete-slicot-port.md
pub fn tf01my(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    mut x: ColMut<'_, f64>,
    mut y: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let (m, p, ny) = (b.ncols(), c.nrows(), u.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if u.ncols() != m {
        return Err(Error::IllegalArgument("U"));
    }
    if x.nrows() != n {
        return Err(Error::IllegalArgument("X"));
    }
    if y.nrows() != ny || y.ncols() != p {
        return Err(Error::IllegalArgument("Y"));
    }
    if p == 0 || ny == 0 {
        return Ok(());
    }
    let mut w = Col::<f64>::zeros(n);
    for k in 0..ny {
        dgemv(Trans::No, 1.0, c, x.as_ref(), 0.0, y.as_mut().row_mut(k).transpose_mut());
        dgemv(Trans::No, 1.0, a, x.as_ref(), 0.0, w.as_mut());
        dgemv(Trans::No, 1.0, b, u.row(k).transpose(), 1.0, w.as_mut());
        x.copy_from(&w);
    }
    dgemm(Trans::No, Trans::Yes, 1.0, u, d, 1.0, y);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn simulate() {
        let a = mat![[0.5, 1.0], [0.0, -0.5]];
        let b = mat![[1.0], [2.0]];
        let c = mat![[1.0, 1.0]];
        let d = mat![[3.0]];
        let u = mat![[1.0], [-1.0], [2.0]];
        let mut x = col![1.0, 1.0];
        let mut y = faer::Mat::<f64>::zeros(3, 1);
        tf01my(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.as_mut(), y.as_mut()).unwrap();
        let (mut x0, mut x1) = (1.0, 1.0);
        for k in 0..3 {
            let uk = u[(k, 0)];
            assert!((y[(k, 0)] - (x0 + x1 + 3.0 * uk)).abs() < 1e-14);
            let (n0, n1) = (0.5 * x0 + x1 + uk, -0.5 * x1 + 2.0 * uk);
            x0 = n0;
            x1 = n1;
        }
        assert!((x[0] - x0).abs() < 1e-14 && (x[1] - x1).abs() < 1e-14);
        let mut y = faer::Mat::<f64>::zeros(2, 1);
        assert!(tf01my(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.as_mut(), y.as_mut()).is_err());
    }

    #[test]
    fn no_states() {
        let e = faer::Mat::<f64>::zeros(0, 0);
        let b = faer::Mat::<f64>::zeros(0, 1);
        let c = faer::Mat::<f64>::zeros(1, 0);
        let d = mat![[2.0]];
        let u = mat![[1.0], [3.0]];
        let mut x = faer::Col::<f64>::zeros(0);
        let mut y = mat![[f64::NAN], [f64::NAN]];
        tf01my(e.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.as_mut(), y.as_mut()).unwrap();
        assert_eq!((y[(0, 0)], y[(1, 0)]), (2.0, 6.0));
    }
}
