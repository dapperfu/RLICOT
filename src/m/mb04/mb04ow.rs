//! MB04OW: QR factorization of a structured `[U; x']` with `U = [[A, B], [0, T, C]]`, by Givens rotations (SSS-MB04OW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::drot::drot;
use faer::{ColMut, MatMut};

/// MB04OW: annihilate `x` (length `m+n`) against the upper trapezoidal `a`
/// (`m x (m+n)`) and the upper triangular `t` (`n x n`), applying the same
/// rotations to the rows of `b` (`m x p`) / `c` (`n x p`) against `d` (length `p`).
///
/// Only the upper trapezoid of `a` and upper triangle of `t` are referenced;
/// `x` is destroyed and `d` holds the transformed vector on exit.
#[allow(clippy::too_many_arguments)]
pub fn mb04ow(
    mut a: MatMut<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut x: ColMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: ColMut<'_, f64>,
) -> Result<()> {
    let (m, n, p) = (a.nrows(), t.nrows(), d.nrows());
    let mn = m + n;
    if a.ncols() != mn {
        return Err(Error::IllegalArgument("A"));
    }
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if x.nrows() != mn {
        return Err(Error::IllegalArgument("X"));
    }
    if b.nrows() != m || b.ncols() != p {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != n || c.ncols() != p {
        return Err(Error::IllegalArgument("C"));
    }
    for i in 0..m {
        let (cs, sn, r) = dlartg(a[(i, i)], x[i]);
        a[(i, i)] = r;
        let k = mn - i - 1;
        drot(a.as_mut().row_mut(i).subcols_mut(i + 1, k).transpose_mut(), x.as_mut().subrows_mut(i + 1, k), cs, sn);
        drot(b.as_mut().row_mut(i).transpose_mut(), d.as_mut(), cs, sn);
    }
    for i in 0..n {
        let (cs, sn, r) = dlartg(t[(i, i)], x[m + i]);
        t[(i, i)] = r;
        let k = n - i - 1;
        drot(t.as_mut().row_mut(i).subcols_mut(i + 1, k).transpose_mut(), x.as_mut().subrows_mut(m + i + 1, k), cs, sn);
        drot(c.as_mut().row_mut(i).transpose_mut(), d.as_mut(), cs, sn);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Col, Mat};

    #[test]
    fn orthogonal_triangularization() {
        let (m, n, p) = (3, 2, 2);
        let mn = m + n;
        // Full (m+n+1) x (mn + p) matrix [[A, B], [0 T, C], [x', d']].
        let up = Mat::from_fn(mn, mn, |i, j| if i <= j { 1.0 + ((i + 2 * j) % 4) as f64 } else { 0.0 });
        let rhs = Mat::from_fn(mn, p, |i, j| (i as f64) - 0.5 * j as f64);
        let x = Col::from_fn(mn, |i| 0.5 * i as f64 - 1.0);
        let d = Col::from_fn(p, |i| 1.0 + i as f64);
        let full = Mat::from_fn(mn + 1, mn + p, |i, j| {
            if i < mn {
                if j < mn { up[(i, j)] } else { rhs[(i, j - mn)] }
            } else if j < mn {
                x[j]
            } else {
                d[j - mn]
            }
        });
        let mut a = up.subrows(0, m).to_owned();
        let mut t = up.submatrix(m, m, n, n).to_owned();
        let mut b = rhs.subrows(0, m).to_owned();
        let mut c = rhs.subrows(m, n).to_owned();
        let (mut xw, mut dw) = (x.clone(), d.clone());
        mb04ow(a.as_mut(), t.as_mut(), xw.as_mut(), b.as_mut(), c.as_mut(), dw.as_mut()).unwrap();
        let out = Mat::from_fn(mn + 1, mn + p, |i, j| {
            if i < m {
                if j < mn { if j >= i { a[(i, j)] } else { 0.0 } } else { b[(i, j - mn)] }
            } else if i < mn {
                if j < m || j < i { 0.0 } else if j < mn { t[(i - m, j - m)] } else { c[(i - m, j - mn)] }
            } else if j < mn {
                0.0
            } else {
                dw[j - mn]
            }
        });
        // Q orthogonal => out'out == full'full.
        let g1: Mat<f64> = full.transpose() * &full;
        let g2: Mat<f64> = out.transpose() * &out;
        assert!((&g1 - &g2).norm_max() < 1e-11);
        let e = |n| Mat::<f64>::zeros(0, n);
        mb04ow(e(0).as_mut(), e(0).as_mut(), Col::<f64>::zeros(0).as_mut(), e(0).as_mut(), e(0).as_mut(), Col::<f64>::zeros(0).as_mut()).unwrap();
        assert!(mb04ow(a.as_mut(), t.as_mut(), Col::<f64>::zeros(1).as_mut(), b.as_mut(), c.as_mut(), dw.as_mut()).is_err());
    }
}
