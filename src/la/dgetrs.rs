//! DGETRS: solve `op(A) * X = B` with the LU factors from DGETRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::simd;
use crate::types::Trans;
use faer::{MatMut, MatRef};

/// DGETRS: overwrite `b` with the solution of `op(A) x = b`, where `lu` and
/// `ipiv` are the output of `dgetrf` for the square `A`.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dgetrs(trans: Trans, lu: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) {
    let n = lu.nrows();
    assert_eq!(lu.ncols(), n);
    assert_eq!(b.nrows(), n);
    assert_eq!(ipiv.len(), n);
    let swap = |b: &mut MatMut<'_, f64>, i: usize, p: usize| {
        if i != p {
            for c in 0..b.ncols() {
                let t = b[(i, c)];
                b[(i, c)] = b[(p, c)];
                b[(p, c)] = t;
            }
        }
    };
    if trans == Trans::No {
        for (i, &p) in ipiv.iter().enumerate() {
            swap(&mut b, i, p);
        }
        for c in 0..b.ncols() {
            simd::with_mat_col(b.as_mut(), c, |x| {
                // Column axpys as reference DTRSM; -x*l added rounds like x*l subtracted.
                for j in 0..n {
                    if x[j] != 0.0 {
                        let (head, tail) = x.split_at_mut(j + 1);
                        simd::axpy(-head[j], &simd::mat_col(lu, j)[j + 1..], tail);
                    }
                }
                for j in (0..n).rev() {
                    if x[j] != 0.0 {
                        let col = simd::mat_col(lu, j);
                        x[j] /= col[j];
                        simd::axpy(-x[j], &col[..j], &mut x[..j]);
                    }
                }
            });
        }
    } else {
        for c in 0..b.ncols() {
            simd::with_mat_col(b.as_mut(), c, |x| {
                // Ordered column dots, keeping the serial summation order.
                for j in 0..n {
                    let col = simd::mat_col(lu, j);
                    let mut s = x[j];
                    for (l, xi) in col[..j].iter().zip(&x[..j]) {
                        s -= l * xi;
                    }
                    x[j] = s / col[j];
                }
                for j in (0..n).rev() {
                    let col = simd::mat_col(lu, j);
                    let mut s = x[j];
                    for (l, xi) in col[j + 1..].iter().zip(&x[j + 1..]) {
                        s -= l * xi;
                    }
                    x[j] = s;
                }
            });
        }
        for (i, &p) in ipiv.iter().enumerate().rev() {
            swap(&mut b, i, p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::{mat, Mat};

    #[test]
    fn solves_both_transposes() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let x = mat![[1.0, -1.0], [2.0, 0.5], [3.0, 4.0]];
        let mut lu = a.clone();
        let (ipiv, _) = dgetrf(lu.as_mut());
        for t in [Trans::No, Trans::Yes] {
            let mut b: Mat<f64> = if t == Trans::No { &a * &x } else { a.transpose() * &x };
            dgetrs(t, lu.as_ref(), &ipiv, b.as_mut());
            for i in 0..3 {
                for j in 0..2 {
                    assert!((b[(i, j)] - x[(i, j)]).abs() < 1e-12);
                }
            }
        }
    }
}
