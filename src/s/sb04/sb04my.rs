//! SB04MY: build and solve the order-M Hessenberg system for one column of
//! the Hessenberg–Schur Sylvester solver (SSS-SB04MY).
//! Reference: Req: SSS-SB04MY, plans/20261218_173616_complete-slicot-port.md

use super::sb04mw::sb04mw;
use crate::error::{Error, Result};
use crate::la::simd::axpy_col;
use faer::{MatMut, MatRef};

/// SB04MY: update column `ind` (0-based; Fortran IND - 1) of the `m`-by-`n`
/// matrix `c` for `AX + XB^T = C`, with `a` the `m`-by-`m` upper Hessenberg
/// matrix and `b` the `n`-by-`n` real Schur matrix with a 1-by-1 diagonal
/// block at `ind`. Columns after `ind` must already hold the solution.
///
/// A singular system gives `Error::Computation` with INFO = Fortran IND
/// (`ind + 1`).
/// Purpose: one-column step of SB04MD.
/// Reference: Req: SSS-SB04MY, plans/20261218_173616_complete-slicot-port.md
pub fn sb04my(ind: usize, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (c.nrows(), c.ncols());
    if a.nrows() != m || a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if ind >= n {
        return Err(Error::IllegalArgument("IND"));
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    // Reference: plans/20261220_092515_simd-slowdown-fixes.md
    let (mut left, right) = c.as_mut().split_at_col_mut(ind + 1);
    for i in ind + 1..n {
        axpy_col(-b[(ind, i)], right.as_ref().col(i - ind - 1), left.as_mut().col_mut(ind));
    }
    // Row i (0-based) stores columns max(i-1, 0)..m, then the rhs at m*(m+3)/2.
    let mut d = Vec::with_capacity(m * (m + 1) / 2 + 2 * m);
    for i in 0..m {
        let j0 = i.saturating_sub(1);
        for j in j0..m {
            d.push(a[(i, j)] + if i == j { b[(ind, ind)] } else { 0.0 });
        }
    }
    d.resize(m * (m + 3) / 2, 0.0);
    d.extend((0..m).map(|i| c[(i, ind)]));
    d.resize(m * (m + 1) / 2 + 2 * m, 0.0);
    let ipr = sb04mw(m, &mut d).map_err(|_| Error::Computation { info: (ind + 1) as i32, reason: "singular matrix" })?;
    for i in 0..m {
        c[(i, ind)] = d[ipr[i]];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_one_column() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        let b = mat![[2.0, 1.0], [0.0, -3.0]];
        let x = Mat::from_fn(3, 2, |i, j| 1.0 + i as f64 - j as f64 * 0.5);
        let mut c = &a * &x + &x * b.transpose();
        for i in 0..3 {
            c[(i, 1)] = x[(i, 1)];
        }
        sb04my(0, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        for i in 0..3 {
            assert!((c[(i, 0)] - x[(i, 0)]).abs() < 1e-12, "{i}");
        }
    }

    #[test]
    fn singular() {
        let a = mat![[1.0]];
        let b = mat![[-1.0]];
        let mut c = mat![[1.0]];
        assert!(matches!(sb04my(0, a.as_ref(), b.as_ref(), c.as_mut()), Err(Error::Computation { info: 1, .. })));
    }
}
