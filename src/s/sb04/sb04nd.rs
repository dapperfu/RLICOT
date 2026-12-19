//! SB04ND: solve the Sylvester equation `AX + XB = C` with A and/or B in
//! Hessenberg or Schur form (SSS-SB04ND).
//! Reference: Req: SSS-SB04ND, plans/20261218_173616_complete-slicot-port.md

use super::sb04nv::{sb04nv, AbSchr};
use super::sb04nw::sb04nw;
use super::sb04nx::sb04nx;
use super::sb04ny::{sb04ny, Rc};
use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dtrsyl::dtrsyl;
use crate::types::Uplo;
use faer::{Col, MatMut, MatRef};

/// Which of A and B are in Schur form (ABSCHU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbSchu {
    /// 'A': A in Schur form, B in Hessenberg form.
    A,
    /// 'B': B in Schur form, A in Hessenberg form.
    B,
    /// 'S': both in Schur form.
    S,
}

/// SB04ND: overwrite the `n`-by-`m` matrix `c` with the solution X of
/// `AX + XB = C`, `a` (`n`-by-`n`, upper/lower per `ula`) and `b`
/// (`m`-by-`m`, per `ulb`) in Hessenberg or real Schur form as selected by
/// `abschu`. `tol <= 0` uses EPS. If both are upper Schur, DTRSYL is used
/// and `tol` is not referenced.
///
/// A (numerically) singular system gives `Error::Computation` with INFO = 1.
/// Purpose: Hessenberg-Schur Sylvester back substitution of Golub, Nash and Van Loan.
/// Reference: Req: SSS-SB04ND, plans/20261218_173616_complete-slicot-port.md
pub fn sb04nd(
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
    if n == 0 || m == 0 {
        return Ok(());
    }
    let singular = || Error::Computation { info: 1, reason: "numerically singular matrix" };
    if abschu == AbSchu::S && ula == Uplo::Upper && ulb == Uplo::Upper {
        let r = dtrsyl(1, a, b, c.as_mut());
        return if r.perturbed || r.scale != 1.0 { Err(singular()) } else { Ok(()) };
    }
    let tol1 = if tol <= 0.0 { dlamch(Mach::Eps) } else { tol };
    let abschr = match abschu {
        AbSchu::S => {
            if n > m {
                AbSchr::A
            } else {
                AbSchr::B
            }
        }
        AbSchu::A => AbSchr::A,
        AbSchu::B => AbSchr::B,
    };
    // Recursion over the Schur matrix: columns of B or rows of A.
    let (schur, k, ul_s) = if abschr == AbSchr::B { (b, m, ulb) } else { (a, n, ula) };
    let forward = (abschr == AbSchr::B) == (ul_s == Uplo::Upper);
    let mut idx: Vec<usize> = (0..k).collect();
    if !forward {
        idx.reverse();
    }
    let mut p = 0;
    while p < k {
        let i = idx[p];
        let two = p + 1 < k && {
            let nx = idx[p + 1];
            if abschr == AbSchr::B { schur[(nx, i)] != 0.0 } else { schur[(i, nx)] != 0.0 }
        };
        if !two {
            let mut d = sb04nw(abschr, ul_s, c.as_ref(), i, schur)?;
            if abschr == AbSchr::B {
                sb04ny(Rc::Row, ula, a, schur[(i, i)], d.as_mut(), tol1).map_err(|_| singular())?;
                c.as_mut().col_mut(i).copy_from(&d);
            } else {
                sb04ny(Rc::Column, ulb, b, schur[(i, i)], d.as_mut(), tol1).map_err(|_| singular())?;
                c.as_mut().row_mut(i).copy_from(d.transpose());
            }
            p += 1;
        } else {
            let ip = i.min(idx[p + 1]);
            let v = sb04nv(abschr, ul_s, c.as_ref(), ip, schur)?;
            let mut d = Col::from_fn(v.len(), |q| v[q]);
            let (s11, s21, s12, s22) = (schur[(ip, ip)], schur[(ip + 1, ip)], schur[(ip, ip + 1)], schur[(ip + 1, ip + 1)]);
            let (h, rc, ul) = if abschr == AbSchr::B { (a, Rc::Row, ula) } else { (b, Rc::Column, ulb) };
            sb04nx(rc, ul, h, s11, s21, s12, s22, d.as_mut(), tol1).map_err(|_| singular())?;
            for q in 0..d.nrows() / 2 {
                if abschr == AbSchr::B {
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
        let mut c = a * &x + &x * b;
        sb04nd(abschu, ula, ulb, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).unwrap();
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
        assert!(sb04nd(AbSchu::B, Uplo::Upper, Uplo::Upper, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).is_err());
        assert!(sb04nd(AbSchu::S, Uplo::Upper, Uplo::Upper, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).is_err());
    }
}
