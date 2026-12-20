//! SB04MU: build and solve the order-2M system for two columns of the
//! Hessenberg–Schur Sylvester solver (SSS-SB04MU).
//! Reference: Req: SSS-SB04MU, plans/20261218_173616_complete-slicot-port.md

use super::sb04mr::sb04mr;
use crate::error::{Error, Result};
use crate::la::simd::{axpy, mat_col, with_mat_col};
use faer::{MatMut, MatRef};

/// SB04MU: update columns `ind - 1` and `ind` (0-based; Fortran IND - 1 and
/// IND) of the `m`-by-`n` matrix `c` for `AX + XB^T = C`, with `a` the
/// `m`-by-`m` upper Hessenberg matrix and `b` the `n`-by-`n` real Schur
/// matrix whose 2-by-2 diagonal block sits at `ind - 1..=ind`.
/// Columns after `ind` must already hold the solution.
///
/// A singular system gives `Error::Computation` with INFO = Fortran IND
/// (`ind + 1`).
/// Purpose: two-column step of SB04MD.
/// Reference: Req: SSS-SB04MU, plans/20261218_173616_complete-slicot-port.md
pub fn sb04mu(ind: usize, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (c.nrows(), c.ncols());
    if a.nrows() != m || a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if ind < 1 || ind >= n {
        return Err(Error::IllegalArgument("IND"));
    }
    let i1 = ind - 1;
    // Reference: plans/20261219_184953_simd-vectorization.md
    let (mut left, right) = c.as_mut().split_at_col_mut(ind + 1);
    for t in [i1, ind] {
        with_mat_col(left.as_mut(), t, |ct| {
            for i in ind + 1..n {
                axpy(-b[(t, i)], &mat_col(right.as_ref(), i - ind - 1), ct);
            }
        });
    }
    // Compact row-wise storage (1-based indices as in the Fortran).
    let m2 = 2 * m;
    let mut d = vec![0.0; m2 * (m2 + 1) / 2 + 3 * m2];
    let mut k1: isize = -1;
    let mut k = m2 as isize;
    let mut i2 = m * (m2 + 5);
    for i in 1..=m {
        let mut k2 = 0isize;
        for j in i.saturating_sub(1).max(1)..=m {
            k1 += 2;
            k2 = k1 + k;
            let (p1, p2) = ((k1 - 1) as usize, (k2 - 1) as usize);
            let t = a[(i - 1, j - 1)];
            if i != j {
                d[p1] = t;
                d[p1 + 1] = 0.0;
                if j > i {
                    d[p2] = 0.0;
                }
                d[p2 + 1] = t;
            } else {
                d[p1] = t + b[(i1, i1)];
                d[p1 + 1] = b[(i1, ind)];
                d[p2] = b[(ind, i1)];
                d[p2 + 1] = t + b[(ind, ind)];
            }
        }
        k1 = k2;
        k -= i.min(2) as isize;
        i2 += 2;
        d[i2 - 1] = c[(i - 1, ind)];
        d[i2 - 2] = c[(i - 1, i1)];
    }
    let ipr = sb04mr(m2, &mut d).map_err(|_| Error::Computation { info: (ind + 1) as i32, reason: "singular matrix" })?;
    for i in 0..m {
        c[(i, i1)] = d[ipr[2 * i]];
        c[(i, ind)] = d[ipr[2 * i + 1]];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_two_columns() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        let b = mat![[1.0, 2.0, 1.0], [-3.0, 1.0, 2.0], [0.0, 0.0, 4.0]];
        let x = Mat::from_fn(3, 3, |i, j| 1.0 + i as f64 - j as f64 * 0.5);
        let c0 = &a * &x + &x * b.transpose();
        let mut c = c0.clone();
        for i in 0..3 {
            c[(i, 2)] = x[(i, 2)];
        }
        sb04mu(1, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        for i in 0..3 {
            for j in 0..2 {
                assert!((c[(i, j)] - x[(i, j)]).abs() < 1e-12, "{i} {j}");
            }
        }
    }

    #[test]
    fn singular_and_bad_index() {
        let a = mat![[0.0]];
        let b = Mat::<f64>::zeros(2, 2);
        let mut c = Mat::<f64>::zeros(1, 2);
        assert!(matches!(sb04mu(1, a.as_ref(), b.as_ref(), c.as_mut()), Err(Error::Computation { info: 2, .. })));
        assert!(sb04mu(0, a.as_ref(), b.as_ref(), c.as_mut()).is_err());
    }
}
