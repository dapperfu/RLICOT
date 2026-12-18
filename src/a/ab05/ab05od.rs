//! AB05OD: rowwise concatenation (parallel connection, separate inputs) of two systems (SSS-AB05OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatRef};

/// AB05OD: state-space model of `y = y1 + alpha*y2` with separate inputs
/// `u = [u1; u2]`: `A = diag(A1, A2)`, `B = diag(B1, B2)`,
/// `C = [C1, alpha*C2]`, `D = [D1, alpha*D2]`. Both systems have p1
/// outputs. Returns `(A, B, C, D)`. The Fortran OVER option has no
/// counterpart: outputs are always new matrices.
///
/// Purpose: Port of SLICOT AB05OD.
/// Reference: Req: SSS-AB05OD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn ab05od(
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
    let (n1, m1, p1) = (a1.nrows(), b1.ncols(), c1.nrows());
    let (n2, m2) = (a2.nrows(), b2.ncols());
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
    if b2.nrows() != n2 {
        return Err(Error::IllegalArgument("B2"));
    }
    if c2.nrows() != p1 || c2.ncols() != n2 {
        return Err(Error::IllegalArgument("C2"));
    }
    if d2.nrows() != p1 || d2.ncols() != m2 {
        return Err(Error::IllegalArgument("D2"));
    }
    let (n, m) = (n1 + n2, m1 + m2);
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, m);
    let mut c = Mat::<f64>::zeros(p1, n);
    let mut d = Mat::<f64>::zeros(p1, m);
    a.as_mut().submatrix_mut(0, 0, n1, n1).copy_from(a1);
    a.as_mut().submatrix_mut(n1, n1, n2, n2).copy_from(a2);
    b.as_mut().submatrix_mut(0, 0, n1, m1).copy_from(b1);
    b.as_mut().submatrix_mut(n1, m1, n2, m2).copy_from(b2);
    c.as_mut().submatrix_mut(0, 0, p1, n1).copy_from(c1);
    c.as_mut().submatrix_mut(0, n1, p1, n2).copy_from(alpha * c2);
    d.as_mut().submatrix_mut(0, 0, p1, m1).copy_from(d1);
    d.as_mut().submatrix_mut(0, m1, p1, m2).copy_from(alpha * d2);
    Ok((a, b, c, d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn blocks_and_errors() {
        let (a, b, c, d) = ab05od(
            2.0, mat![[1.0]].as_ref(), mat![[2.0]].as_ref(), mat![[3.0]].as_ref(),
            mat![[4.0]].as_ref(), mat![[5.0]].as_ref(), mat![[6.0]].as_ref(),
            mat![[7.0]].as_ref(), mat![[8.0]].as_ref(),
        )
        .unwrap();
        assert_eq!(a, mat![[1.0, 0.0], [0.0, 5.0]]);
        assert_eq!(b, mat![[2.0, 0.0], [0.0, 6.0]]);
        assert_eq!(c, mat![[3.0, 14.0]]);
        assert_eq!(d, mat![[4.0, 16.0]]);
        let z = Mat::<f64>::zeros(0, 0);
        let r = ab05od(
            1.0, z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(),
            mat![[1.0]].as_ref(), z.as_ref(),
        );
        assert!(matches!(r, Err(Error::IllegalArgument("C2"))));
    }
}
