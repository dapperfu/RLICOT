//! AB05RD: closed loop for mixed output and state feedback (SSS-AB05RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::ab05sd;
use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Result of [`ab05rd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab05rd {
    /// Reciprocal condition number of `I - alpha*D*F` (1 when D is absent).
    pub rcond: f64,
    /// `n x mv` closed-loop input matrix `Bc = B1*G`.
    pub bc: Mat<f64>,
    /// `pz x n` closed-loop output matrix `Cc = H*C1`.
    pub cc: Mat<f64>,
    /// `pz x mv` closed-loop feedthrough `Dc = H*D1*G` (`None` when D is absent).
    pub dc: Option<Mat<f64>>,
}

/// AB05RD: closed loop of `(A, B, C, D)` with `u = alpha*F*y + beta*K*x + G*v`,
/// `z = H*y`. On exit `a` holds `Ac = A1 + beta*B1*K`, `b` holds `B1`, `c`
/// holds `C1 + beta*D1*K` and `d` holds `D1`, where `(A1, B1, C1, D1)` is the
/// AB05SD output-feedback loop. `f = None` means F = I (then p = m);
/// `d = None` means D = 0. `f` is not referenced when `alpha = 0`, `k` when
/// `beta = 0`. INFO = 1 when `I - alpha*D*F` is singular.
/// Purpose: Close output and state feedback loops with input/output conversion.
/// Reference: Req: SSS-AB05RD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab05rd(
    alpha: f64,
    beta: f64,
    mut a: MatMut<'_, f64>,
    b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: Option<MatMut<'_, f64>>,
    f: Option<MatRef<'_, f64>>,
    k: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    h: MatRef<'_, f64>,
) -> Result<Ab05rd> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let mv = g.ncols();
    let pz = h.nrows();
    if beta != 0.0 && (k.nrows() != m || k.ncols() != n) {
        return Err(Error::IllegalArgument("K"));
    }
    if g.nrows() != m {
        return Err(Error::IllegalArgument("G"));
    }
    if h.ncols() != p {
        return Err(Error::IllegalArgument("H"));
    }
    let mut out = Ab05rd {
        rcond: 1.0,
        bc: Mat::zeros(n, mv),
        cc: Mat::zeros(pz, n),
        dc: d.as_ref().map(|_| Mat::zeros(pz, mv)),
    };
    // AB05SD checks the shapes of A, B, C, D and F.
    if n.max(m.min(p)).max(mv.min(pz)) == 0 {
        ab05sd(0.0, a.as_mut(), b, c.as_mut(), d.as_mut().map(|x| x.as_mut()), None)?;
        return Ok(out);
    }
    let mut b = b;
    out.rcond = ab05sd(alpha, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut().map(|x| x.as_mut()), f)?;
    if beta != 0.0 && n > 0 {
        dgemm(Trans::No, Trans::No, beta, b.as_ref(), k, 1.0, a.as_mut());
        if let Some(d) = &d {
            dgemm(Trans::No, Trans::No, beta, d.as_ref(), k, 1.0, c.as_mut());
        }
    }
    dgemm(Trans::No, Trans::No, 1.0, b.as_ref(), g, 0.0, out.bc.as_mut());
    if n > 0 {
        dgemm(Trans::No, Trans::No, 1.0, h, c.as_ref(), 0.0, out.cc.as_mut());
    }
    if let (Some(d), Some(dc)) = (&d, out.dc.as_mut()) {
        let mut w = Mat::<f64>::zeros(p, mv);
        dgemm(Trans::No, Trans::No, 1.0, d.as_ref(), g, 0.0, w.as_mut());
        dgemm(Trans::No, Trans::No, 1.0, h, w.as_ref(), 0.0, dc.as_mut());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_loop() {
        // a=1,b=1,c=1,d=0.5, u = 1*y + 2*x + 3*v, z = 4*y.
        let (mut a, mut b, mut c, mut d) = (mat![[1.0]], mat![[1.0]], mat![[1.0]], mat![[0.5]]);
        let f = mat![[1.0]];
        let r = ab05rd(1.0, 2.0, a.as_mut(), b.as_mut(), c.as_mut(), Some(d.as_mut()), Some(f.as_ref()),
            mat![[2.0]].as_ref(), mat![[3.0]].as_ref(), mat![[4.0]].as_ref()).unwrap();
        // E = 1 - 0.5 = 0.5: C1 = 2, D1 = 1, A1 = 1 + 2 = 3, B1 = 1 + 1 = 2.
        assert!((a[(0, 0)] - 11.0).abs() < 1e-14); // 3 + 2*2*2
        assert!((c[(0, 0)] - 6.0).abs() < 1e-14); // 2 + 2*1*2
        assert!((r.bc[(0, 0)] - 6.0).abs() < 1e-14);
        assert!((r.cc[(0, 0)] - 24.0).abs() < 1e-14);
        assert!((r.dc.unwrap()[(0, 0)] - 12.0).abs() < 1e-14);
    }
}
