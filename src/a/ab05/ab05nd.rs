//! AB05ND: feedback inter-connection of two systems (SSS-AB05ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::linalg::solvers::Solve;
use faer::{Mat, MatRef};

/// AB05ND: state-space model `(A, B, C, D)` of the feedback connection
/// `u1 = u + alpha*y2`, `u2 = y1`, `y = y1` of system 1 `(A1, B1, C1, D1)`
/// (n1 states, m1 inputs, p1 outputs) and system 2 `(A2, B2, C2, D2)`
/// (n2 states, p1 inputs, m1 outputs).
///
/// With `E = (I + alpha*D1*D2)^-1` and `F = I - alpha*D2*E*D1`:
/// `D = E*D1`, `C = [E*C1, -alpha*D*C2]`, `B = [B1*F; B2*D]` and
/// `A = [A1 - alpha*B1*F*D2*C1, -alpha*B1*F*C2; B2*E*C1, A2 - alpha*B2*D*C2]`.
/// Returns `(A, B, C, D)`. Fails with INFO = 1 when `I + alpha*D1*D2` is
/// exactly singular. The Fortran OVER option (overlapping storage) has no
/// counterpart: outputs are always new matrices.
///
/// Purpose: Port of SLICOT AB05ND.
/// Reference: Req: SSS-AB05ND, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn ab05nd(
    alpha: f64,
    a1: MatRef<'_, f64>,
    b1: MatRef<'_, f64>,
    c1: MatRef<'_, f64>,
    d1: MatRef<'_, f64>,
    a2: MatRef<'_, f64>,
    b2: MatRef<'_, f64>,
    c2: MatRef<'_, f64>,
    d2: MatRef<'_, f64>,
) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    let n1 = a1.nrows();
    let m1 = b1.ncols();
    let p1 = c1.nrows();
    let n2 = a2.nrows();
    if a1.ncols() != n1 {
        return Err(Error::IllegalArgument("A1"));
    }
    if b1.nrows() != n1 {
        return Err(Error::IllegalArgument("B1"));
    }
    if c1.ncols() != n1 {
        return Err(Error::IllegalArgument("C1"));
    }
    if d1.nrows() != p1 || d1.ncols() != m1 {
        return Err(Error::IllegalArgument("D1"));
    }
    if a2.ncols() != n2 {
        return Err(Error::IllegalArgument("A2"));
    }
    if b2.nrows() != n2 || b2.ncols() != p1 {
        return Err(Error::IllegalArgument("B2"));
    }
    if c2.nrows() != m1 || c2.ncols() != n2 {
        return Err(Error::IllegalArgument("C2"));
    }
    if d2.nrows() != m1 || d2.ncols() != p1 {
        return Err(Error::IllegalArgument("D2"));
    }
    let n = n1 + n2;
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, m1);
    let mut c = Mat::<f64>::zeros(p1, n);
    let mut d = Mat::<f64>::zeros(p1, m1);
    if n.max(m1.min(p1)) == 0 {
        return Ok((a, b, c, d));
    }
    // E^-1 = I + alpha*D1*D2, factored by LU with partial pivoting (DGETRF).
    let mut f = Mat::<f64>::identity(m1, m1);
    let mut ec1 = Mat::<f64>::zeros(p1, n1);
    if p1 > 0 {
        let einv = Mat::<f64>::identity(p1, p1) + alpha * (d1 * d2);
        let lu = einv.partial_piv_lu();
        let u = lu.U();
        if (0..p1).any(|i| u[(i, i)] == 0.0) {
            return Err(Error::Computation { info: 1, reason: "I + ALPHA*D1*D2 is singular" });
        }
        d = lu.solve(d1);
        ec1 = lu.solve(c1);
        f = f - alpha * (d2 * &d);
    }
    let bf = b1 * &f;
    let b2d = b2 * &d;
    let dc2 = -alpha * (&d * c2);
    b.as_mut().submatrix_mut(0, 0, n1, m1).copy_from(&bf);
    b.as_mut().submatrix_mut(n1, 0, n2, m1).copy_from(&b2d);
    c.as_mut().submatrix_mut(0, 0, p1, n1).copy_from(&ec1);
    c.as_mut().submatrix_mut(0, n1, p1, n2).copy_from(&dc2);
    let a11 = a1 - alpha * (&bf * (d2 * c1));
    let a12 = -alpha * (&bf * c2);
    let a21 = b2 * &ec1;
    let a22 = a2 - alpha * (&b2d * c2);
    a.as_mut().submatrix_mut(0, 0, n1, n1).copy_from(&a11);
    a.as_mut().submatrix_mut(0, n1, n1, n2).copy_from(&a12);
    a.as_mut().submatrix_mut(n1, 0, n2, n1).copy_from(&a21);
    a.as_mut().submatrix_mut(n1, n1, n2, n2).copy_from(&a22);
    Ok((a, b, c, d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn static_gain_loop_and_errors() {
        // Pure gains d1, d2: closed-loop gain is d1 / (1 + alpha*d1*d2).
        let z = Mat::<f64>::zeros(0, 0);
        let b0 = Mat::<f64>::zeros(0, 1);
        let c0 = Mat::<f64>::zeros(1, 0);
        let (a, _, _, d) = ab05nd(
            1.0, z.as_ref(), b0.as_ref(), c0.as_ref(), mat![[2.0]].as_ref(),
            z.as_ref(), b0.as_ref(), c0.as_ref(), mat![[3.0]].as_ref(),
        )
        .unwrap();
        assert_eq!(a.nrows(), 0);
        assert!((d[(0, 0)] - 2.0 / 7.0).abs() < 1e-15);
        let r = ab05nd(
            -0.5, z.as_ref(), b0.as_ref(), c0.as_ref(), mat![[2.0]].as_ref(),
            z.as_ref(), b0.as_ref(), c0.as_ref(), mat![[1.0]].as_ref(),
        );
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        let r = ab05nd(
            1.0, mat![[1.0]].as_ref(), z.as_ref(), z.as_ref(), z.as_ref(),
            z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(),
        );
        assert!(matches!(r, Err(Error::IllegalArgument("B1"))));
    }
}
