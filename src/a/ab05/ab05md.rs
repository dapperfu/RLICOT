//! AB05MD: state-space model of the cascaded inter-connection of two systems (SSS-AB05MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Uplo;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};

/// AB05MD: cascade `y = G2(G1(u))` of `G1 = (a1, b1, c1, d1)` (`n1` states,
/// `m1` inputs, `p1` outputs) and `G2 = (a2, b2, c2, d2)` (`n2` states, `p1`
/// inputs, `p2` outputs). With `Uplo::Lower` the result is
/// `A = [A1 0; B2*C1 A2]`, `B = [B1; B2*D1]`, `C = [D2*C1 C2]`, `D = D2*D1`;
/// with `Uplo::Upper` the state order is `(x2, x1)`:
/// `A = [A2 B2*C1; 0 A1]`, `B = [B2*D1; B1]`, `C = [C2 D2*C1]`.
/// Returns `(A, B, C, D)`. The Fortran OVER option (array overlap) has no counterpart: outputs are new.
/// Purpose: Build the series connection of two linear systems.
/// Reference: Req: SSS-AB05MD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab05md(
    uplo: Uplo,
    a1: MatRef<'_, f64>,
    b1: MatRef<'_, f64>,
    c1: MatRef<'_, f64>,
    d1: MatRef<'_, f64>,
    a2: MatRef<'_, f64>,
    b2: MatRef<'_, f64>,
    c2: MatRef<'_, f64>,
    d2: MatRef<'_, f64>,
) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    let (n1, m1, p1) = (a1.nrows(), b1.ncols(), d1.nrows());
    let (n2, p2) = (a2.nrows(), d2.nrows());
    if a1.ncols() != n1 {
        return Err(Error::IllegalArgument("A1"));
    }
    if b1.nrows() != n1 {
        return Err(Error::IllegalArgument("B1"));
    }
    if c1.nrows() != p1 || c1.ncols() != n1 {
        return Err(Error::IllegalArgument("C1"));
    }
    if d1.ncols() != m1 {
        return Err(Error::IllegalArgument("D1"));
    }
    if a2.ncols() != n2 {
        return Err(Error::IllegalArgument("A2"));
    }
    if b2.nrows() != n2 || b2.ncols() != p1 {
        return Err(Error::IllegalArgument("B2"));
    }
    if c2.nrows() != p2 || c2.ncols() != n2 {
        return Err(Error::IllegalArgument("C2"));
    }
    if d2.ncols() != p1 {
        return Err(Error::IllegalArgument("D2"));
    }
    let n = n1 + n2;
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, m1);
    let mut c = Mat::<f64>::zeros(p2, n);
    let mut d = Mat::<f64>::zeros(p2, m1);
    // Row/column offsets of the x1 and x2 blocks.
    let (i1, i2) = match uplo {
        Uplo::Lower => (0, n1),
        Uplo::Upper => (n2, 0),
    };
    a.as_mut().submatrix_mut(i1, i1, n1, n1).copy_from(a1);
    a.as_mut().submatrix_mut(i2, i2, n2, n2).copy_from(a2);
    matmul(a.as_mut().submatrix_mut(i2, i1, n2, n1), Accum::Replace, b2, c1, 1.0, Par::Seq);
    b.as_mut().submatrix_mut(i1, 0, n1, m1).copy_from(b1);
    matmul(b.as_mut().submatrix_mut(i2, 0, n2, m1), Accum::Replace, b2, d1, 1.0, Par::Seq);
    matmul(c.as_mut().submatrix_mut(0, i1, p2, n1), Accum::Replace, d2, c1, 1.0, Par::Seq);
    c.as_mut().submatrix_mut(0, i2, p2, n2).copy_from(c2);
    matmul(d.as_mut(), Accum::Replace, d2, d1, 1.0, Par::Seq);
    Ok((a, b, c, d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn cascade_both_orders() {
        let a1 = mat![[1.0]];
        let b1 = mat![[2.0, 0.0]];
        let c1 = mat![[3.0]];
        let d1 = mat![[1.0, 4.0]];
        let a2 = mat![[5.0]];
        let b2 = mat![[6.0]];
        let c2 = mat![[7.0], [8.0]];
        let d2 = mat![[1.0], [2.0]];
        let (la, lb, lc, ld) = ab05md(Uplo::Lower, a1.as_ref(), b1.as_ref(), c1.as_ref(), d1.as_ref(), a2.as_ref(), b2.as_ref(), c2.as_ref(), d2.as_ref()).unwrap();
        assert_eq!(la, mat![[1.0, 0.0], [18.0, 5.0]]);
        assert_eq!(lb, mat![[2.0, 0.0], [6.0, 24.0]]);
        assert_eq!(lc, mat![[3.0, 7.0], [6.0, 8.0]]);
        assert_eq!(ld, mat![[1.0, 4.0], [2.0, 8.0]]);
        let (ua, ub, uc, _) = ab05md(Uplo::Upper, a1.as_ref(), b1.as_ref(), c1.as_ref(), d1.as_ref(), a2.as_ref(), b2.as_ref(), c2.as_ref(), d2.as_ref()).unwrap();
        assert_eq!(ua, mat![[5.0, 18.0], [0.0, 1.0]]);
        assert_eq!(ub, mat![[6.0, 24.0], [2.0, 0.0]]);
        assert_eq!(uc, mat![[7.0, 3.0], [8.0, 6.0]]);
        assert!(ab05md(Uplo::Lower, a1.as_ref(), b1.as_ref(), c1.as_ref(), d1.as_ref(), a2.as_ref(), c2.as_ref(), c2.as_ref(), d2.as_ref()).is_err());
    }
}
