//! SB04RD: solve the discrete-time Sylvester equation `X + AXB = C` with A
//! and/or B in Hessenberg or Schur form (SSS-SB04RD).
//! Reference: Req: SSS-SB04RD, plans/20261218_173616_complete-slicot-port.md

use super::sb04nd::AbSchu;
use super::sb04py::sb04py;
use super::sb04rv::{sb04rv, Sb04rvAbSchr};
use super::sb04rw::sb04rw;
use super::sb04rx::{sb04rx, Sb04rxRc};
use super::sb04ry::{sb04ry, RowCol};
use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::types::{Trans, Uplo};
use faer::{Col, MatMut, MatRef};

/// SB04RD: overwrite the `n`-by-`m` matrix `c` with the solution X of
/// `X + AXB = C`, `a` (`n`-by-`n`, upper/lower per `ula`) and `b`
/// (`m`-by-`m`, per `ulb`) in Hessenberg or real Schur form as selected by
/// `abschu`. `tol <= 0` uses EPS. If both are upper Schur, SB04PY is used
/// and `tol` is not referenced.
///
/// A (numerically) singular system gives `Error::Computation` with INFO = 1.
/// Purpose: Hessenberg-Schur back substitution for the discrete Sylvester equation.
/// Rationale: same recursion order and SB04RV/RW/RX/RY steps as the Fortran.
/// Reference: Req: SSS-SB04RD, plans/20261218_173616_complete-slicot-port.md
pub fn sb04rd(
    abschu: AbSchu,
    ula: Uplo,
    ulb: Uplo,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<()> {
    let (n, m) = (a.nrows(), b.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != m {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != n || c.ncols() != m {
        return Err(Error::IllegalArgument("C"));
    }
    if n.max(m) == 0 {
        return Ok(());
    }
    let singular = || Error::Computation { info: 1, reason: "numerically singular matrix" };
    if abschu == AbSchu::S && ula == Uplo::Upper && ulb == Uplo::Upper {
        let r = sb04py(Trans::No, Trans::No, 1, a, b, c.as_mut())?;
        return if r.perturbed || r.scale != 1.0 { Err(singular()) } else { Ok(()) };
    }
    let tol1 = if tol <= 0.0 { dlamch(Mach::Eps) } else { tol };
    let abschr = match abschu {
        AbSchu::S if n > m => Sb04rvAbSchr::A,
        AbSchu::S => Sb04rvAbSchr::B,
        AbSchu::A => Sb04rvAbSchr::A,
        AbSchu::B => Sb04rvAbSchr::B,
    };
    // (schur matrix, other matrix, its uplo, other uplo, order); forward
    // recursion for upper B or lower A.
    let (s, h, uls, ulh, k) = if abschr == Sb04rvAbSchr::B { (b, a, ulb, ula, m) } else { (a, b, ula, ulb, n) };
    let forward = (abschr == Sb04rvAbSchr::B) == (uls == Uplo::Upper);
    let (rc1, rc2) = if abschr == Sb04rvAbSchr::B {
        (RowCol::Rows, Sb04rxRc::Row)
    } else {
        (RowCol::Columns, Sb04rxRc::Column)
    };
    // Off-diagonal of the Schur matrix that couples step i with the next one.
    let coupled = |i: usize, nx: usize| if abschr == Sb04rvAbSchr::B { s[(nx, i)] != 0.0 } else { s[(i, nx)] != 0.0 };
    let mut p = 0;
    while p < k {
        let i = if forward { p } else { k - 1 - p };
        let two = p + 1 < k && coupled(i, if forward { i + 1 } else { i - 1 });
        if !two {
            let v = sb04rw(abschr, uls, c.as_ref(), i, s, h)?;
            let mut d = Col::from_fn(v.len(), |q| v[q]);
            sb04ry(rc1, ulh, h, s[(i, i)], d.as_mut(), tol1).map_err(|_| singular())?;
            for q in 0..d.nrows() {
                if abschr == Sb04rvAbSchr::B {
                    c[(q, i)] = d[q];
                } else {
                    c[(i, q)] = d[q];
                }
            }
            p += 1;
        } else {
            let ip = if forward { i } else { i - 1 };
            let mut d = sb04rv(abschr, uls, c.as_ref(), ip, s, h)?;
            let (s11, s21, s12, s22) = (s[(ip, ip)], s[(ip + 1, ip)], s[(ip, ip + 1)], s[(ip + 1, ip + 1)]);
            sb04rx(rc2, ulh, h, s11, s21, s12, s22, &mut d, tol1).map_err(|_| singular())?;
            for q in 0..d.len() / 2 {
                if abschr == Sb04rvAbSchr::B {
                    c[(q, ip)] = d[2 * q];
                    c[(q, ip + 1)] = d[2 * q + 1];
                } else {
                    c[(ip, q)] = d[2 * q];
                    c[(ip + 1, q)] = d[2 * q + 1];
                }
            }
            p += 2;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn check(abschu: AbSchu, ula: Uplo, ulb: Uplo, a: &Mat<f64>, b: &Mat<f64>) {
        let x = Mat::from_fn(a.nrows(), b.nrows(), |i, j| 1.0 + i as f64 - 0.7 * j as f64);
        let mut c = &x + a * &x * b;
        sb04rd(abschu, ula, ulb, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).unwrap();
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                assert!((c[(i, j)] - x[(i, j)]).abs() < 1e-10, "{abschu:?} {ula:?} {ulb:?} ({i},{j})");
            }
        }
    }

    #[test]
    fn all_forms() {
        let hu = mat![[1.0, 2.0, 3.0, 1.0], [4.0, 5.0, 6.0, 2.0], [0.0, 7.0, 8.0, 1.0], [0.0, 0.0, 2.0, 3.0]];
        let su = mat![[2.0, 1.0, 0.5], [-3.0, 2.0, 1.0], [0.0, 0.0, 4.0]];
        let su2 = mat![[3.0, 1.0, 0.5, 1.0], [0.0, 1.0, 2.0, 1.0], [0.0, -2.0, 1.0, 0.3], [0.0, 0.0, 0.0, 5.0]];
        let hl = hu.transpose().to_owned();
        let sl = su.transpose().to_owned();
        let sl2 = su2.transpose().to_owned();
        for (ula, ha, sa) in [(Uplo::Upper, &hu, &su2), (Uplo::Lower, &hl, &sl2)] {
            for (ulb, sb) in [(Uplo::Upper, &su), (Uplo::Lower, &sl)] {
                check(AbSchu::B, ula, ulb, ha, sb);
                check(AbSchu::S, ula, ulb, sa, sb);
            }
        }
        let hb3 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        for (ula, sa) in [(Uplo::Upper, &su2), (Uplo::Lower, &sl2)] {
            check(AbSchu::A, ula, Uplo::Upper, sa, &hb3);
            check(AbSchu::A, ula, Uplo::Lower, sa, &hb3.transpose().to_owned());
        }
    }

    #[test]
    fn singular() {
        let a = mat![[1.0]];
        let b = mat![[-1.0]];
        let mut c = mat![[1.0]];
        assert!(sb04rd(AbSchu::B, Uplo::Upper, Uplo::Upper, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).is_err());
        assert!(sb04rd(AbSchu::S, Uplo::Upper, Uplo::Upper, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).is_err());
    }
}
