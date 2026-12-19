//! SB04MD: solve the continuous-time Sylvester equation `AX + XB = C` by the
//! Hessenberg-Schur method (SSS-SB04MD).
//! Reference: Req: SSS-SB04MD, plans/20261218_173616_complete-slicot-port.md

use super::sb04mu::sb04mu;
use super::sb04my::sb04my;
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dgehrd::dgehrd;
use crate::la::dormhr::dormhr;
use crate::types::{Side, Trans};
use faer::{Mat, MatMut};

/// SB04MD: overwrite the `n`-by-`m` matrix `c` with the solution X of
/// `AX + XB = C` for general `a` (`n`-by-`n`) and `b` (`m`-by-`m`).
/// On exit `a` holds the upper Hessenberg form H of A with the DGEHRD
/// reflectors below the first subdiagonal, `b` holds the real Schur form S of
/// B' and the returned matrix is the orthogonal Z with `Z' B' Z = S`.
///
/// Errors: `Error::Computation` with INFO = i (1 <= i <= m) when the QR
/// algorithm on B' failed, or INFO = m + i when the system for column i of X
/// is singular.
/// Purpose: Hessenberg-Schur Sylvester solver of Golub, Nash and Van Loan.
/// Rationale: same LAPACK steps as the Fortran (DGEES, DGEHRD, DORMHR); the
/// DGEMM/DGEMV branch choice only affects workspace, so one product is used.
/// Assumptions: SB04MY/SB04MU read only the Hessenberg part of A; a copy with
/// the reflectors cleared is passed to them.
/// Reference: Req: SSS-SB04MD, plans/20261218_173616_complete-slicot-port.md
pub fn sb04md(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, mut c: MatMut<'_, f64>) -> Result<Mat<f64>> {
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
    let mut z = Mat::<f64>::zeros(m, m);
    if n == 0 || m == 0 {
        return Ok(z);
    }
    // B <- B' then its Schur factorization.
    for i in 1..m {
        for j in 0..i {
            let t = b[(j, i)];
            b[(j, i)] = b[(i, j)];
            b[(i, j)] = t;
        }
    }
    let (mut wr, mut wi) = (vec![0.0; m], vec![0.0; m]);
    dgees(b.as_mut(), z.as_mut(), &mut wr, &mut wi)?;
    let tau: Vec<f64> = dgehrd(0, n, a.as_mut()).iter().copied().collect();
    dormhr(Side::Left, Trans::Yes, a.as_ref(), &tau, c.as_mut());
    let f = c.as_ref() * &z;
    c.copy_from(&f);
    let h = Mat::from_fn(n, n, |i, j| if i <= j + 1 { a[(i, j)] } else { 0.0 });
    let shift = |e: Error| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + m as i32, reason },
        e => e,
    };
    let mut ind = m;
    while ind > 1 {
        if b[(ind - 1, ind - 2)] == 0.0 {
            sb04my(ind - 1, h.as_ref(), b.as_ref(), c.as_mut()).map_err(shift)?;
            ind -= 1;
        } else {
            sb04mu(ind - 1, h.as_ref(), b.as_ref(), c.as_mut()).map_err(shift)?;
            ind -= 2;
        }
    }
    if ind == 1 {
        sb04my(0, h.as_ref(), b.as_ref(), c.as_mut()).map_err(shift)?;
    }
    dormhr(Side::Left, Trans::No, a.as_ref(), &tau, c.as_mut());
    let f = c.as_ref() * z.transpose();
    c.copy_from(&f);
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn solves() {
        let a = mat![[1.0, 2.0, 3.0], [6.0, 7.0, 8.0], [9.0, 2.0, 3.0]];
        let b = mat![[7.0, 2.0, 3.0], [2.0, 1.0, 2.0], [3.0, 4.0, 1.0]];
        let x = Mat::from_fn(3, 3, |i, j| 1.0 + i as f64 - 0.7 * j as f64);
        let mut c = &a * &x + &x * &b;
        let (mut a1, mut b1) = (a.clone(), b.clone());
        sb04md(a1.as_mut(), b1.as_mut(), c.as_mut()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((c[(i, j)] - x[(i, j)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn singular() {
        let mut a = mat![[1.0]];
        let mut b = mat![[-1.0]];
        let mut c = mat![[1.0]];
        assert!(matches!(sb04md(a.as_mut(), b.as_mut(), c.as_mut()), Err(Error::Computation { info: 2, .. })));
    }
}
