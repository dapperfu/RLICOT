//! DGESV: solve A X = B by LU factorisation with partial pivoting.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::simd;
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
/// Reference: plans/20261219_184953_simd-vectorization.md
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
                // a - l*akj == a + (-akj)*l exactly, so the axpy keeps the bits.
                col_axpy(a.as_mut(), -akj, k, j, k + 1);
            }
        }
    }
    if info != 0 {
        return Err(Error::Computation { info: info as i32, reason: "U(i,i) is exactly zero" });
    }
    let a = a.as_ref();
    for c in 0..b.ncols() {
        simd::with_mat_col(b.as_mut(), c, |x| {
            for k in 0..n {
                x.swap(k, ipiv[k]);
            }
            for k in 0..n {
                let (head, tail) = x.split_at_mut(k + 1);
                simd::axpy(-head[k], &simd::mat_col(a, k)[k + 1..], tail);
            }
            for k in (0..n).rev() {
                let col = simd::mat_col(a, k);
                x[k] /= col[k];
                simd::axpy(-x[k], &col[..k], &mut x[..k]);
            }
        });
    }
    Ok(ipiv)
}

/// Purpose: `a[r0.., dst] += alpha * a[r0.., src]` on contiguous column slices.
/// Rationale: lets the O(n^3) rank-1 update vectorize; strided views are copied.
/// Reference: plans/20261219_184953_simd-vectorization.md
fn col_axpy(a: MatMut<'_, f64>, alpha: f64, src: usize, dst: usize, r0: usize) {
    let len = a.nrows() - r0;
    let (x, y) = a.two_cols_mut(src, dst);
    let x = simd::col_slice(x.as_ref().subrows(r0, len));
    simd::with_col_mut(y.subrows_mut(r0, len), |y| simd::axpy(alpha, &x, y));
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
