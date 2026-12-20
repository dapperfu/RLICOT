//! AB07ND: inverse of a state-space system with invertible D (SSS-AB07ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetri::dgetri;
use crate::la::dlange::{dlange, Norm};
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::MatMut;

/// AB07ND: overwrite `(a, b, c, d)` with the inverse system
/// `Ai = A - B inv(D) C`, `Bi = -B inv(D)`, `Ci = inv(D) C`, `Di = inv(D)`.
///
/// Returns `(rcond, warning)`: RCOND of D and `warning = true` for Fortran
/// INFO = M+1 (RCOND < EPS; results computed but possibly inaccurate).
/// Exactly singular D (INFO = i) gives `Error::Computation { info: i }`.
/// Purpose: Invert a square system for model matching and inversion tasks.
/// Reference: Req: SSS-AB07ND, plans/20261218_173616_complete-slicot-port.md
pub fn ab07nd(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
) -> Result<(f64, bool)> {
    let n = a.nrows();
    let m = d.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() != m {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 {
        return Ok((1.0, false));
    }
    let (ipiv, info) = dgetrf(d.as_mut());
    if let Some(i) = info {
        return Err(Error::Computation { info: i as i32, reason: "D is exactly singular" });
    }
    /* Purpose: Take DNORM of the LU factors, after DGETRF, as AB07ND.f lines 193 and 207 do.
     * Rationale: RCOND and the INFO = M+1 warning must match the Fortran, which passes that norm to DGECON.
     * Reference: plans/20261219_211924_check-known-mismatches.md */
    let dnorm = dlange(Norm::One, d.as_ref());
    let rcond = dgecon(Norm::One, d.as_ref(), dnorm);
    let warning = rcond < EPS;
    dgetri(d.as_mut(), &ipiv);
    if n > 0 {
        let b0 = b.to_owned();
        dgemm(Trans::No, Trans::No, -1.0, b0.as_ref(), d.as_ref(), 0.0, b.as_mut());
        dgemm(Trans::No, Trans::No, 1.0, b.as_ref(), c.as_ref(), 1.0, a.as_mut());
        let c0 = c.to_owned();
        dgemm(Trans::No, Trans::No, 1.0, d.as_ref(), c0.as_ref(), 0.0, c.as_mut());
    }
    Ok((rcond, warning))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn inverse_system_and_singular() {
        let mut a = mat![[1.0, 0.0], [0.0, 2.0]];
        let mut b = mat![[1.0], [2.0]];
        let mut c = mat![[3.0, 4.0]];
        let mut d = mat![[2.0]];
        let (r, w) = ab07nd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        assert_eq!((r, w), (1.0, false));
        assert_eq!(d, mat![[0.5]]);
        assert_eq!(b, mat![[-0.5], [-1.0]]);
        assert_eq!(c, mat![[1.5, 2.0]]);
        assert_eq!(a, mat![[-0.5, -2.0], [-3.0, -2.0]]);
        let mut d = mat![[0.0]];
        let e = ab07nd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
    }
}
