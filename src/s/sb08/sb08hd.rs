//! SB08HD: state-space system G = Q * R^-1 from a right coprime factorization (SSS-SB08HD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dtrsm::dtrsm;
use crate::la::level3::dgemm;
use crate::m::ma02::ma02gd;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// `x = x * DR^-1` from the factorization `P*DR = L*U` held in `lu`, `ipiv`.
fn right_solve(lu: MatRef<'_, f64>, ipiv: &[usize], mut x: MatMut<'_, f64>) -> Result<()> {
    dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, lu, x.as_mut());
    dtrsm(Side::Right, Uplo::Lower, Trans::No, Diag::Unit, 1.0, lu, x.as_mut());
    ma02gd(x, 0, ipiv.len() - 1, ipiv, -1)
}

/// SB08HD: given `Q = (AQR, BQR, CQ, DQ)` in `a`, `b`, `c`, `d` and
/// `R = (AQR, BQR, CR, DR)` (`cr`, `dr`), overwrite `a`, `b`, `c`, `d` with
/// `A = AQR - BQR*DR^-1*CR`, `B = BQR*DR^-1`, `C = CQ - DQ*DR^-1*CR`,
/// `D = DQ*DR^-1`. Dimensions: `a` n-by-n, `b` n-by-m, `c` p-by-n, `d`
/// p-by-m, `cr` m-by-n, `dr` m-by-m. `dr` is overwritten by its DGETRF LU factors.
///
/// Returns `(rcond, warning)`: the reciprocal 1-norm condition estimate of DR
/// (1 when m = 0), and `warning = true` when `rcond <= eps` (Fortran INFO = 2,
/// results still computed). An exactly singular DR is INFO = 1 (error; `a`,
/// `b`, `c`, `d` unchanged).
/// Reference: Req: SSS-SB08HD, plans/20261218_173616_complete-slicot-port.md
pub fn sb08hd(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    cr: MatRef<'_, f64>,
    mut dr: MatMut<'_, f64>,
) -> Result<(f64, bool)> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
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
    if cr.nrows() != m || cr.ncols() != n {
        return Err(Error::IllegalArgument("CR"));
    }
    if dr.nrows() != m || dr.ncols() != m {
        return Err(Error::IllegalArgument("DR"));
    }
    if m == 0 {
        return Ok((1.0, false));
    }
    let drnorm = dlange(Norm::One, dr.as_ref());
    let (ipiv, info) = dgetrf(dr.as_mut());
    if info.is_some() {
        return Err(Error::Computation { info: 1, reason: "the matrix DR is singular" });
    }
    right_solve(dr.as_ref(), &ipiv, b.as_mut())?;
    dgemm(Trans::No, Trans::No, -1.0, b.as_ref(), cr, 1.0, a.as_mut());
    right_solve(dr.as_ref(), &ipiv, d.as_mut())?;
    dgemm(Trans::No, Trans::No, -1.0, d.as_ref(), cr, 1.0, c.as_mut());
    let rcond = dgecon(Norm::One, dr.as_ref(), drnorm);
    Ok((rcond, rcond <= dlamch(Mach::Eps)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn formulas() {
        let a0 = mat![[1.0, 2.0], [0.0, -1.0]];
        let b0 = mat![[1.0, 0.0], [2.0, -1.0]];
        let c0 = mat![[1.0, 3.0]];
        let d0 = mat![[0.5, 1.0]];
        let cr = mat![[1.0, -1.0], [0.0, 2.0]];
        let dr0 = mat![[2.0, 1.0], [4.0, 3.0]];
        let inv = mat![[1.5, -0.5], [-2.0, 1.0]];
        let (mut a, mut b, mut c, mut d, mut dr) = (a0.clone(), b0.clone(), c0.clone(), d0.clone(), dr0.clone());
        let (rcond, warn) = sb08hd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), cr.as_ref(), dr.as_mut()).unwrap();
        let be: Mat<f64> = &b0 * &inv;
        let de: Mat<f64> = &d0 * &inv;
        assert!((&b - &be).norm_max() < 1e-14 && (&d - &de).norm_max() < 1e-14);
        assert!((&a - (&a0 - &be * &cr)).norm_max() < 1e-14);
        assert!((&c - (&c0 - &de * &cr)).norm_max() < 1e-14);
        assert!((rcond - 1.0 / 21.0).abs() < 1e-15 && !warn);
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        let e = sb08hd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), cr.as_ref(), s.as_mut());
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
    }
}
