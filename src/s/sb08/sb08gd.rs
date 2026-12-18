//! SB08GD: state-space system G = R^-1 * Q from a left coprime factorization (SSS-SB08GD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{MatMut, MatRef};

/// SB08GD: given `Q = (AQR, BQ, CQR, DQ)` in `a`, `b`, `c`, `d` and
/// `R = (AQR, BR, CQR, DR)` (`br`, `dr`), overwrite `a`, `b`, `c`, `d` with
/// `A = AQR - BR*DR^-1*CQR`, `B = BQ - BR*DR^-1*DQ`, `C = DR^-1*CQR`,
/// `D = DR^-1*DQ`. Dimensions: `a` n-by-n, `b` n-by-m, `c` p-by-n, `d`
/// p-by-m, `br` n-by-p, `dr` p-by-p. `dr` is overwritten by its DGETRF LU factors.
///
/// Returns `(rcond, warning)`: the reciprocal 1-norm condition estimate of DR
/// (1 when p = 0), and `warning = true` when `rcond <= eps` (Fortran INFO = 2,
/// results still computed). An exactly singular DR is INFO = 1 (error; `a`,
/// `b`, `c`, `d` unchanged).
/// Reference: Req: SSS-SB08GD, plans/20261218_173616_complete-slicot-port.md
pub fn sb08gd(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    br: MatRef<'_, f64>,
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
    if br.nrows() != n || br.ncols() != p {
        return Err(Error::IllegalArgument("BR"));
    }
    if dr.nrows() != p || dr.ncols() != p {
        return Err(Error::IllegalArgument("DR"));
    }
    if p == 0 {
        return Ok((1.0, false));
    }
    let drnorm = dlange(Norm::One, dr.as_ref());
    let (ipiv, info) = dgetrf(dr.as_mut());
    if info.is_some() {
        return Err(Error::Computation { info: 1, reason: "the matrix DR is singular" });
    }
    dgetrs(Trans::No, dr.as_ref(), &ipiv, c.as_mut());
    dgemm(Trans::No, Trans::No, -1.0, br, c.as_ref(), 1.0, a.as_mut());
    dgetrs(Trans::No, dr.as_ref(), &ipiv, d.as_mut());
    dgemm(Trans::No, Trans::No, -1.0, br, d.as_ref(), 1.0, b.as_mut());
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
        let b0 = mat![[1.0], [2.0]];
        let c0 = mat![[1.0, 0.0], [2.0, 1.0]];
        let d0 = mat![[0.5], [1.0]];
        let br = mat![[1.0, -1.0], [0.0, 2.0]];
        let dr0 = mat![[2.0, 1.0], [4.0, 3.0]];
        let inv = mat![[1.5, -0.5], [-2.0, 1.0]];
        let (mut a, mut b, mut c, mut d, mut dr) = (a0.clone(), b0.clone(), c0.clone(), d0.clone(), dr0.clone());
        let (rcond, warn) = sb08gd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), br.as_ref(), dr.as_mut()).unwrap();
        let ce: Mat<f64> = &inv * &c0;
        let de: Mat<f64> = &inv * &d0;
        assert!((&c - &ce).norm_max() < 1e-14 && (&d - &de).norm_max() < 1e-14);
        assert!((&a - (&a0 - &br * &ce)).norm_max() < 1e-14);
        assert!((&b - (&b0 - &br * &de)).norm_max() < 1e-14);
        // ||DR||_1 = 6, ||DR^-1||_1 = 3.5.
        assert!((rcond - 1.0 / 21.0).abs() < 1e-15 && !warn);
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        let e = sb08gd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), br.as_ref(), s.as_mut());
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
        let z = Mat::<f64>::zeros(2, 0);
        let r = sb08gd(a.as_mut(), b.as_mut(), Mat::zeros(0, 2).as_mut(), Mat::zeros(0, 1).as_mut(), z.as_ref(), Mat::zeros(0, 0).as_mut());
        assert_eq!(r, Ok((1.0, false)));
    }
}
