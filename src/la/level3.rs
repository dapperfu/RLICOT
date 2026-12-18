//! Level 3 BLAS: DGEMM, DTRMM, DSYRK, DSYR2K, products done by faer.
//! Only the stated triangle of a triangular/symmetric operand is read or
//! written; BETA = 0 never reads C. Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::types::{Diag, Side, Trans, Uplo};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

fn op(t: Trans, a: MatRef<'_, f64>) -> MatRef<'_, f64> {
    if t == Trans::Yes { a.transpose() } else { a }
}

/// `c = beta * c` with BETA = 0 setting zero without reading c.
fn scale(beta: f64, mut c: MatMut<'_, f64>) {
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        for j in 0..c.ncols() {
            for i in 0..c.nrows() {
                c[(i, j)] *= beta;
            }
        }
    }
}

/// Dense copy of the `uplo` triangle of square `a` (zeros elsewhere, unit diagonal if `Diag::Unit`).
pub fn triangle(uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        if i == j && diag == Diag::Unit {
            1.0
        } else if (uplo == Uplo::Upper && i <= j) || (uplo == Uplo::Lower && i >= j) {
            a[(i, j)]
        } else {
            0.0
        }
    })
}

/// DGEMM: `c = alpha * op(a) * op(b) + beta * c`.
pub fn dgemm(
    ta: Trans,
    tb: Trans,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    beta: f64,
    mut c: MatMut<'_, f64>,
) {
    let (a, b) = (op(ta, a), op(tb, b));
    assert!(a.nrows() == c.nrows() && b.ncols() == c.ncols() && a.ncols() == b.nrows());
    scale(beta, c.as_mut());
    if alpha != 0.0 && a.ncols() > 0 {
        matmul(c, Accum::Add, a, b, alpha, Par::Seq);
    }
}

/// DTRMM: `b = alpha * op(a) * b` (`Side::Left`) or `b = alpha * b * op(a)` (`Side::Right`).
pub fn dtrmm(
    side: Side,
    uplo: Uplo,
    ta: Trans,
    diag: Diag,
    alpha: f64,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
) {
    assert_eq!(a.nrows(), a.ncols());
    if alpha == 0.0 {
        b.fill(0.0);
        return;
    }
    let t = triangle(uplo, diag, a);
    let t = op(ta, t.as_ref());
    let mut r = Mat::<f64>::zeros(b.nrows(), b.ncols());
    match side {
        Side::Left => {
            assert_eq!(a.nrows(), b.nrows());
            matmul(r.as_mut(), Accum::Replace, t, b.as_ref(), alpha, Par::Seq);
        }
        Side::Right => {
            assert_eq!(a.nrows(), b.ncols());
            matmul(r.as_mut(), Accum::Replace, b.as_ref(), t, alpha, Par::Seq);
        }
        Side::Both => panic!("dtrmm: Side::Both is not a valid side"),
    }
    b.copy_from(&r);
}

/// Write `alpha * p + beta * c` into the `uplo` triangle of `c` only (BETA = 0 never reads c).
pub(crate) fn update_triangle(uplo: Uplo, alpha: f64, p: MatRef<'_, f64>, beta: f64, mut c: MatMut<'_, f64>) {
    let n = c.nrows();
    for j in 0..n {
        let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..n };
        for i in rows {
            let old = if beta == 0.0 { 0.0 } else { beta * c[(i, j)] };
            c[(i, j)] = old + alpha * p[(i, j)];
        }
    }
}

/// DSYRK: `c = alpha * op(a) * op(a)^T + beta * c` on the `uplo` triangle,
/// with `op(a) = a` for `Trans::No`, `a^T` for `Trans::Yes`.
pub fn dsyrk(uplo: Uplo, trans: Trans, alpha: f64, a: MatRef<'_, f64>, beta: f64, c: MatMut<'_, f64>) {
    let a = op(trans, a);
    assert!(c.nrows() == c.ncols() && a.nrows() == c.nrows());
    let mut p = Mat::<f64>::zeros(a.nrows(), a.nrows());
    if alpha != 0.0 {
        matmul(p.as_mut(), Accum::Replace, a, a.transpose(), 1.0, Par::Seq);
    }
    update_triangle(uplo, alpha, p.as_ref(), beta, c);
}

/// DSYR2K: `c = alpha * (op(a) op(b)^T + op(b) op(a)^T) + beta * c` on the `uplo` triangle.
pub fn dsyr2k(
    uplo: Uplo,
    trans: Trans,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    beta: f64,
    c: MatMut<'_, f64>,
) {
    let (a, b) = (op(trans, a), op(trans, b));
    assert!(c.nrows() == c.ncols() && a.nrows() == c.nrows() && a.shape() == b.shape());
    let mut p = Mat::<f64>::zeros(a.nrows(), a.nrows());
    if alpha != 0.0 {
        matmul(p.as_mut(), Accum::Replace, a, b.transpose(), 1.0, Par::Seq);
        matmul(p.as_mut(), Accum::Add, b, a.transpose(), 1.0, Par::Seq);
    }
    update_triangle(uplo, alpha, p.as_ref(), beta, c);
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn gemm() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut c = mat![[f64::NAN, f64::NAN], [f64::NAN, f64::NAN]];
        dgemm(Trans::No, Trans::Yes, 1.0, a.as_ref(), a.as_ref(), 0.0, c.as_mut());
        assert_eq!(c, mat![[5.0, 11.0], [11.0, 25.0]]);
        dgemm(Trans::Yes, Trans::No, 1.0, a.as_ref(), a.as_ref(), -1.0, c.as_mut());
        assert_eq!(c, mat![[5.0, 3.0], [3.0, -5.0]]);
    }

    #[test]
    fn trmm() {
        let a = mat![[2.0, 1.0], [99.0, 3.0]];
        let b = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut x = b.clone();
        dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, a.as_ref(), x.as_mut());
        assert_eq!(x, mat![[5.0, 8.0], [9.0, 12.0]]);
        let mut x = b.clone();
        dtrmm(Side::Right, Uplo::Upper, Trans::Yes, Diag::Unit, 2.0, a.as_ref(), x.as_mut());
        // b * [[1,0],[1,1]] * 2
        assert_eq!(x, mat![[6.0, 4.0], [14.0, 8.0]]);
    }

    #[test]
    fn syrk_syr2k() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut c = mat![[1.0, 7.0], [7.0, 1.0]];
        dsyrk(Uplo::Lower, Trans::No, 1.0, a.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[6.0, 7.0], [18.0, 26.0]]);
        let b = mat![[1.0, 0.0], [0.0, 1.0]];
        let mut c = mat![[0.0, 0.0], [0.0, 0.0]];
        dsyr2k(Uplo::Upper, Trans::Yes, 1.0, a.as_ref(), b.as_ref(), 0.0, c.as_mut());
        // a^T + a
        assert_eq!(c, mat![[2.0, 5.0], [0.0, 8.0]]);
    }
}
