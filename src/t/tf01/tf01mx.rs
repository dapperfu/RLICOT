//! TF01MX: output sequence of a system given by its system matrix S (SSS-TF01MX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, Col, ColMut, Mat, MatRef, Par};

/// TF01MX: with S = [A B; C D] ((N+P)-by-(N+M), N = `x.nrows()`), compute
/// [x(k+1); y(k)] = S [x(k); u(k)] for k = 1..NY. `u` is NY-by-M (row k =
/// u(k)'); the NY-by-P output (row k = y(k)') is returned, and `x` holds
/// x(1) on entry and x(NY+1) on exit (unchanged when P = 0 or NY = 0).
///
/// Purpose: Simulation of an LTI system stored as one system matrix.
/// Rationale: The Fortran blocks several time steps into DWORK for speed;
/// one matrix-vector product per step gives the same results.
/// Reference: Req: SSS-TF01MX, plans/20261218_173616_complete-slicot-port.md
pub fn tf01mx(s: MatRef<'_, f64>, u: MatRef<'_, f64>, mut x: ColMut<'_, f64>) -> Result<Mat<f64>> {
    let n = x.nrows();
    if s.nrows() < n || s.ncols() < n {
        return Err(Error::IllegalArgument("S"));
    }
    let (p, m, ny) = (s.nrows() - n, s.ncols() - n, u.nrows());
    if u.ncols() != m {
        return Err(Error::IllegalArgument("U"));
    }
    let mut y = Mat::<f64>::zeros(ny, p);
    if p == 0 || ny == 0 {
        return Ok(y);
    }
    let mut z = Col::<f64>::zeros(n + m);
    let mut w = Col::<f64>::zeros(n + p);
    z.as_mut().subrows_mut(0, n).copy_from(&x);
    for k in 0..ny {
        z.as_mut().subrows_mut(n, m).copy_from(u.row(k).transpose());
        matmul(w.as_mut().as_mat_mut(), Accum::Replace, s, z.as_ref().as_mat(), 1.0, Par::Seq);
        z.as_mut().subrows_mut(0, n).copy_from(w.as_ref().subrows(0, n));
        y.as_mut().row_mut(k).copy_from(w.as_ref().subrows(n, p).transpose());
    }
    x.copy_from(z.as_ref().subrows(0, n));
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn matches_tf01md_form() {
        let s = mat![[0.5, 1.0], [2.0, 1.0]];
        let u = mat![[1.0], [0.0], [0.0]];
        let mut x = col![1.0];
        let y = tf01mx(s.as_ref(), u.as_ref(), x.as_mut()).unwrap();
        assert_eq!(y, mat![[3.0], [3.0], [1.5]]);
        assert_eq!(x[0], 0.375);
        // N = 0: y = u * D'
        let mut x0 = Col::<f64>::zeros(0);
        let y = tf01mx(mat![[2.0]].as_ref(), u.as_ref(), x0.as_mut()).unwrap();
        assert_eq!(y, mat![[2.0], [0.0], [0.0]]);
    }
}
