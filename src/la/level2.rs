//! Level 2 BLAS: DGEMV, DTRMV. Semantics follow reference BLAS (BETA = 0
//! never reads y). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, ColRef, MatRef};

/// DGEMV: `y = alpha * op(a) * x + beta * y`.
pub fn dgemv(
    trans: Trans,
    alpha: f64,
    a: MatRef<'_, f64>,
    x: ColRef<'_, f64>,
    beta: f64,
    mut y: ColMut<'_, f64>,
) {
    let a = if trans == Trans::Yes { a.transpose() } else { a };
    assert_eq!(a.nrows(), y.nrows());
    assert_eq!(a.ncols(), x.nrows());
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        for i in 0..y.nrows() {
            y[i] *= beta;
        }
    }
    if alpha == 0.0 {
        return;
    }
    for j in 0..a.ncols() {
        let t = alpha * x[j];
        for i in 0..a.nrows() {
            y[i] += t * a[(i, j)];
        }
    }
}

/// DTRMV: `x = op(a) * x` for triangular `a` (only the `uplo` triangle is read).
pub fn dtrmv(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, mut x: ColMut<'_, f64>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    // Element (i, j) of op(a), restricted to its triangle.
    let lower = (uplo == Uplo::Lower) != (trans == Trans::Yes);
    let el = |i: usize, j: usize| if trans == Trans::Yes { a[(j, i)] } else { a[(i, j)] };
    let d = |i: usize| if diag == Diag::Unit { 1.0 } else { el(i, i) };
    if lower {
        // x_i depends on x_0..=x_i: go bottom-up.
        for i in (0..n).rev() {
            let mut s = d(i) * x[i];
            for j in 0..i {
                s += el(i, j) * x[j];
            }
            x[i] = s;
        }
    } else {
        for i in 0..n {
            let mut s = d(i) * x[i];
            for j in i + 1..n {
                s += el(i, j) * x[j];
            }
            x[i] = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Col};

    #[test]
    fn gemv() {
        let a = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let mut y = col![f64::NAN, f64::NAN, f64::NAN];
        dgemv(Trans::No, 1.0, a.as_ref(), col![1.0, 1.0].as_ref(), 0.0, y.as_mut());
        assert_eq!(y, col![3.0, 7.0, 11.0]);
        let mut z = col![1.0, 1.0];
        dgemv(Trans::Yes, 2.0, a.as_ref(), col![1.0, 0.0, 1.0].as_ref(), 1.0, z.as_mut());
        assert_eq!(z, col![13.0, 17.0]);
    }

    #[test]
    fn trmv() {
        // Other triangle holds junk that must be ignored.
        let a = mat![[2.0, 1.0, 3.0], [99.0, 4.0, 5.0], [99.0, 99.0, 6.0]];
        let u = mat![[2.0, 1.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]];
        let x0 = col![1.0, 2.0, 3.0];
        for trans in [Trans::No, Trans::Yes] {
            let mut x = x0.clone();
            dtrmv(Uplo::Upper, trans, Diag::NonUnit, a.as_ref(), x.as_mut());
            let op = if trans == Trans::Yes { u.transpose().to_owned() } else { u.clone() };
            let exp: Col<f64> = &op * &x0;
            assert_eq!(x, exp);
        }
        let l = a.transpose().to_owned();
        let mut x = x0.clone();
        dtrmv(Uplo::Lower, Trans::No, Diag::Unit, l.as_ref(), x.as_mut());
        assert_eq!(x, col![1.0, 3.0, 3.0 + 3.0 * 1.0 + 5.0 * 2.0]);
    }
}
