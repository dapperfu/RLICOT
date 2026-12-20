//! DGETRF: LU factorization with partial pivoting, `a = P * L * U`.
//! Unblocked (DGETF2) order of operations, so pivots follow reference LAPACK.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use crate::la::simd;
use faer::MatMut;

/// DGETRF: factor the m-by-n `a` in place into unit lower `L` (below the
/// diagonal) and upper `U`. Returns the 0-based pivot rows (`ipiv[i]` was
/// swapped with row `i`) and `Some(i)` (1-based, as LAPACK INFO) when
/// `U(i,i)` is exactly zero; the factorization is still completed then.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dgetrf(mut a: MatMut<'_, f64>) -> (Vec<usize>, Option<usize>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut ipiv = Vec::with_capacity(k);
    let mut info = None;
    for j in 0..k {
        // IDAMAX: first index of the largest magnitude.
        let mut p = j;
        for i in j + 1..m {
            if a[(i, j)].abs() > a[(p, j)].abs() {
                p = i;
            }
        }
        ipiv.push(p);
        if a[(p, j)] != 0.0 {
            if p != j {
                for c in 0..n {
                    let t = a[(p, c)];
                    a[(p, c)] = a[(j, c)];
                    a[(j, c)] = t;
                }
            }
            let piv = a[(j, j)];
            if piv.abs() >= SAFE_MIN {
                let r = 1.0 / piv;
                for i in j + 1..m {
                    a[(i, j)] *= r;
                }
            } else {
                for i in j + 1..m {
                    a[(i, j)] /= piv;
                }
            }
        } else if info.is_none() {
            info = Some(j + 1);
        }
        for c in j + 1..n {
            let u = a[(j, c)];
            if u != 0.0 {
                // a - l*u == a + (-u)*l exactly, so the axpy keeps the bits.
                col_axpy(a.as_mut(), -u, j, c, j + 1);
            }
        }
    }
    (ipiv, info)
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
    fn reconstructs_pa() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut a = a0.clone();
        let (ipiv, info) = dgetrf(a.as_mut());
        assert_eq!(info, None);
        assert_eq!(ipiv[0], 2);
        let l = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else if i > j { a[(i, j)] } else { 0.0 });
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let mut pa = a0.clone();
        for (i, &p) in ipiv.iter().enumerate() {
            for c in 0..3 {
                let t = pa[(i, c)];
                pa[(i, c)] = pa[(p, c)];
                pa[(p, c)] = t;
            }
        }
        let lu: Mat<f64> = &l * &u;
        for i in 0..3 {
            for j in 0..3 {
                assert!((lu[(i, j)] - pa[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn singular_reports_info() {
        let mut a = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dgetrf(a.as_mut()).1, Some(2));
    }
}
