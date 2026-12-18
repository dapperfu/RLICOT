//! DGETRS: solve with an LU factorization from DGETRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Trans;
use faer::{MatMut, MatRef};

/// DGETRS: overwrite `b` by the solution of `op(A) X = B`, where `lu` and
/// `ipiv` come from `dgetrf` on square `A`.
pub fn dgetrs(trans: Trans, lu: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) {
    let n = lu.nrows();
    assert!(lu.ncols() == n && b.nrows() == n && ipiv.len() == n);
    let swap = |b: &mut MatMut<'_, f64>, i: usize, p: usize| {
        if p != i {
            for c in 0..b.ncols() {
                let t = b[(i, c)];
                b[(i, c)] = b[(p, c)];
                b[(p, c)] = t;
            }
        }
    };
    if trans == Trans::No {
        for i in 0..n {
            swap(&mut b, i, ipiv[i]);
        }
        for c in 0..b.ncols() {
            for j in 0..n {
                let x = b[(j, c)];
                for i in j + 1..n {
                    b[(i, c)] -= x * lu[(i, j)];
                }
            }
            for j in (0..n).rev() {
                b[(j, c)] /= lu[(j, j)];
                let x = b[(j, c)];
                for i in 0..j {
                    b[(i, c)] -= x * lu[(i, j)];
                }
            }
        }
    } else {
        for c in 0..b.ncols() {
            for j in 0..n {
                let s: f64 = (0..j).map(|i| lu[(i, j)] * b[(i, c)]).sum();
                b[(j, c)] = (b[(j, c)] - s) / lu[(j, j)];
            }
            for j in (0..n).rev() {
                let s: f64 = (j + 1..n).map(|i| lu[(i, j)] * b[(i, c)]).sum();
                b[(j, c)] -= s;
            }
        }
        for i in (0..n).rev() {
            swap(&mut b, i, ipiv[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn solve_both() {
        let a = mat![[1.0, 2.0, 0.0], [4.0, 3.0, 1.0], [2.0, -1.0, 5.0]];
        let mut lu = a.clone();
        let (p, _) = dgetrf(lu.as_mut());
        let b = mat![[1.0, 0.0], [2.0, 1.0], [3.0, -1.0]];
        let mut x = b.clone();
        dgetrs(Trans::No, lu.as_ref(), &p, x.as_mut());
        assert!((&a * &x - &b).norm_max() < 1e-14);
        let mut y = b.clone();
        dgetrs(Trans::Yes, lu.as_ref(), &p, y.as_mut());
        assert!((a.transpose() * &y - &b).norm_max() < 1e-14);
    }
}
