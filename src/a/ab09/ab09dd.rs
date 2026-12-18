//! AB09DD: reduced-order model by singular perturbation approximation (SSS-AB09DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::level3::dgemm;
use crate::types::{Dico, Trans};
use faer::MatMut;

/// AB09DD: residualize the last `n - nr` states. With `T = g*I - A22`
/// (g = 0 continuous, 1 discrete), on exit the leading NR-by-NR part of `a`
/// is `Ar = A11 + A12 inv(T) A21`, the leading NR rows of `b` are `Br`,
/// the leading NR columns of `c` are `Cr`, and `d` is `Dr`; the remaining
/// parts are overwritten with intermediate data. Returns RCOND of `T`;
/// INFO = 1 (`Error::Computation`) when `T` is numerically singular.
/// Purpose: Singular perturbation step shared by the balancing-based reducers.
/// Reference: Req: SSS-AB09DD, plans/20261218_173616_complete-slicot-port.md
pub fn ab09dd(
    dico: Dico,
    nr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
) -> Result<f64> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if nr > n {
        return Err(Error::IllegalArgument("NR"));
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
    if nr == n {
        return Ok(1.0);
    }
    let (k, ns) = (nr, n - nr);
    let (top, bot) = a.as_mut().split_at_row_mut(k);
    let (mut a11, a12) = top.split_at_col_mut(k);
    let (mut a21, mut t) = bot.split_at_col_mut(k);
    for j in 0..ns {
        for i in 0..ns {
            t[(i, j)] = -t[(i, j)];
        }
        if dico == Dico::Discrete {
            t[(j, j)] += 1.0;
        }
    }
    let tnorm = dlange(Norm::One, t.as_ref());
    let (ipiv, info) = dgetrf(t.as_mut());
    let singular = Error::Computation { info: 1, reason: "A22 - g*I is numerically singular" };
    if info.is_some() {
        return Err(singular);
    }
    let rcond = dgecon(Norm::One, t.as_ref(), tnorm);
    if rcond <= EPS {
        return Err(singular);
    }
    dgetrs(Trans::No, t.as_ref(), &ipiv, a21.as_mut());
    let (mut b1, mut b2) = b.as_mut().split_at_row_mut(k);
    dgetrs(Trans::No, t.as_ref(), &ipiv, b2.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, a12.as_ref(), a21.as_ref(), 1.0, a11.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, a12.as_ref(), b2.as_ref(), 1.0, b1.as_mut());
    let (mut c1, c2) = c.as_mut().split_at_col_mut(k);
    dgemm(Trans::No, Trans::No, 1.0, c2.as_ref(), a21.as_ref(), 1.0, c1.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, c2.as_ref(), b2.as_ref(), 1.0, d.as_mut());
    Ok(rcond)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_residualization() {
        // A22 = -2: inv(0 - A22) = 1/2.
        let mut a = mat![[-1.0, 1.0], [4.0, -2.0]];
        let mut b = mat![[1.0], [2.0]];
        let mut c = mat![[1.0, 3.0]];
        let mut d = mat![[0.5]];
        let r = ab09dd(Dico::Continuous, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        assert_eq!(r, 1.0);
        assert_eq!(a[(0, 0)], 1.0);
        assert_eq!(b[(0, 0)], 2.0);
        assert_eq!(c[(0, 0)], 7.0);
        assert_eq!(d[(0, 0)], 3.5);
        // Discrete with A22 = 1 makes T singular.
        let mut a = mat![[0.0, 0.0], [0.0, 1.0]];
        let e = ab09dd(Dico::Discrete, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
    }
}
