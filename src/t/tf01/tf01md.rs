//! TF01MD: output sequence of a discrete-time state-space system (SSS-TF01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, Col, ColMut, Mat, MatRef, Par};

/// TF01MD: outputs y(k) = C x(k) + D u(k), x(k+1) = A x(k) + B u(k),
/// k = 1..NY, with `u` the M-by-NY input sequence (column k = u(k)).
/// Returns the P-by-NY output matrix; `x` holds x(1) on entry and x(NY+1)
/// on exit (unchanged when P = 0 or NY = 0, as in the Fortran).
///
/// Purpose: Simulation of an LTI system for given inputs.
/// Reference: Req: SSS-TF01MD, plans/20261218_173616_complete-slicot-port.md
pub fn tf01md(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    mut x: ColMut<'_, f64>,
) -> Result<Mat<f64>> {
    let n = a.nrows();
    let (m, p, ny) = (b.ncols(), c.nrows(), u.ncols());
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
    if u.nrows() != m {
        return Err(Error::IllegalArgument("U"));
    }
    if x.nrows() != n {
        return Err(Error::IllegalArgument("X"));
    }
    let mut y = Mat::<f64>::zeros(p, ny);
    if p == 0 || ny == 0 {
        return Ok(y);
    }
    let mut w = Col::<f64>::zeros(n);
    for k in 0..ny {
        matmul(y.as_mut().col_mut(k).as_mat_mut(), Accum::Replace, c, x.as_ref().as_mat(), 1.0, Par::Seq);
        matmul(w.as_mut().as_mat_mut(), Accum::Replace, a, x.as_ref().as_mat(), 1.0, Par::Seq);
        matmul(w.as_mut().as_mat_mut(), Accum::Add, b, u.col(k).as_mat(), 1.0, Par::Seq);
        x.copy_from(&w);
    }
    matmul(y.as_mut(), Accum::Add, d, u, 1.0, Par::Seq);
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn scalar_system() {
        let (a, b, c, d) = (mat![[0.5]], mat![[1.0]], mat![[2.0]], mat![[1.0]]);
        let u = mat![[1.0, 0.0, 0.0]];
        let mut x = col![1.0];
        let y = tf01md(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.as_mut()).unwrap();
        // x: 1, 1.5, 0.75, 0.375
        assert_eq!(y, mat![[3.0, 3.0, 1.5]]);
        assert_eq!(x[0], 0.375);
    }
}
