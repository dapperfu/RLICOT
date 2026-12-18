//! DGESV: solve A X = B by LU factorisation with partial pivoting.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// DGESV: overwrite square `a` with its LU factors (unit lower L below the
/// diagonal, U on and above) and `b` with the solution X of A X = B.
/// Returns the 0-based pivot rows (`ipiv[k]` was swapped with row `k`).
/// Fails with `Computation { info: i }` (1-based) when U(i,i) is exactly zero;
/// the factorisation is then complete but `b` is left unsolved, as in LAPACK.
///
/// Purpose: LAPACK DGESV for SLICOT callers such as MB05ND.
/// Rationale: Unblocked right-looking DGETF2 order gives LAPACK's pivot choice.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgesv(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Vec<usize>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let mut ipiv = vec![0; n];
    let mut info = 0;
    for k in 0..n {
        // First index of maximum absolute value, as IDAMAX.
        let mut p = k;
        for i in k + 1..n {
            if a[(i, k)].abs() > a[(p, k)].abs() {
                p = i;
            }
        }
        ipiv[k] = p;
        if a[(p, k)] == 0.0 {
            if info == 0 {
                info = k + 1;
            }
            continue;
        }
        if p != k {
            for j in 0..n {
                let t = a[(k, j)];
                a[(k, j)] = a[(p, j)];
                a[(p, j)] = t;
            }
        }
        let piv = a[(k, k)];
        for i in k + 1..n {
            a[(i, k)] /= piv;
        }
        for j in k + 1..n {
            let akj = a[(k, j)];
            if akj != 0.0 {
                for i in k + 1..n {
                    let l = a[(i, k)];
                    a[(i, j)] -= l * akj;
                }
            }
        }
    }
    if info != 0 {
        return Err(Error::Computation { info: info as i32, reason: "U(i,i) is exactly zero" });
    }
    for c in 0..b.ncols() {
        for k in 0..n {
            if ipiv[k] != k {
                let t = b[(k, c)];
                b[(k, c)] = b[(ipiv[k], c)];
                b[(ipiv[k], c)] = t;
            }
        }
        for k in 0..n {
            let x = b[(k, c)];
            for i in k + 1..n {
                b[(i, c)] -= a[(i, k)] * x;
            }
        }
        for k in (0..n).rev() {
            b[(k, c)] /= a[(k, k)];
            let x = b[(k, c)];
            for i in 0..k {
                b[(i, c)] -= a[(i, k)] * x;
            }
        }
    }
    Ok(ipiv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_with_pivoting() {
        let a0 = mat![[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [4.0, -1.0, 3.0]];
        let x = mat![[1.0, -2.0], [2.0, 0.5], [3.0, 1.0]];
        let mut b = &a0 * &x;
        let mut a = a0.clone();
        let ipiv = dgesv(a.as_mut(), b.as_mut()).unwrap();
        assert_eq!(ipiv[0], 2);
        for i in 0..3 {
            for j in 0..2 {
                assert!((b[(i, j)] - x[(i, j)]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn singular_reports_info() {
        let mut a = mat![[1.0, 2.0], [2.0, 4.0]];
        let mut b = Mat::<f64>::zeros(2, 1);
        assert_eq!(
            dgesv(a.as_mut(), b.as_mut()).unwrap_err(),
            Error::Computation { info: 2, reason: "U(i,i) is exactly zero" }
        );
    }
}
