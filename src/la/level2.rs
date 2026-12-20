//! Level 2 BLAS: DGEMV, DTRMV. Semantics follow reference BLAS (BETA = 0
//! never reads y). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, ColRef, MatRef};
use std::borrow::Cow;

/// DGEMV: `y = alpha * op(a) * x + beta * y`.
///
/// Purpose: General matrix-vector product for the SLICOT ports.
/// Rationale: Loops follow reference BLAS DGEMV: no-transpose as column AXPYs, transpose as
/// column dot products, so `a` is always read down contiguous columns.
/// Constraints: Forming the transposed view and walking it by columns read `a` along rows (strided).
/// Reference: plans/20261218_184054_column-order-blas-level2.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dgemv(
    trans: Trans,
    alpha: f64,
    a: MatRef<'_, f64>,
    x: ColRef<'_, f64>,
    beta: f64,
    mut y: ColMut<'_, f64>,
) {
    let (rows, cols) = if trans == Trans::Yes { (a.ncols(), a.nrows()) } else { (a.nrows(), a.ncols()) };
    assert_eq!(rows, y.nrows());
    assert_eq!(cols, x.nrows());
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        for i in 0..y.nrows() {
            y[i] *= beta;
        }
    }
    // Transpose dots use simd::dot (reordered sum). Reference: plans/20261219_184953_simd-vectorization.md
    if alpha == 0.0 {
        return;
    }
    let x = super::simd::col_slice(x);
    if trans == Trans::No {
        for (j, &xj) in x.iter().enumerate() {
            super::simd::axpy_col(alpha * xj, a.col(j), y.as_mut());
        }
    } else {
        for j in 0..a.ncols() {
            let t = super::simd::dot_col_slice(a.col(j), &x);
            y[j] += alpha * t;
        }
    }
}

/// Column `j` of `a` as a slice: borrowed when unit-stride, copied otherwise.
fn column(a: MatRef<'_, f64>, j: usize) -> Cow<'_, [f64]> {
    match a.col(j).try_as_col_major() {
        Some(c) => Cow::Borrowed(c.as_slice()),
        None => Cow::Owned(a.col(j).iter().copied().collect()),
    }
}

/// Run `f` on `x` as a contiguous slice, copying through a buffer when `x` is strided.
fn with_slice(mut x: ColMut<'_, f64>, f: impl FnOnce(&mut [f64])) {
    if let Some(s) = x.as_mut().try_as_col_major_mut() {
        return f(s.as_slice_mut());
    }
    let mut buf: Vec<f64> = x.as_ref().iter().copied().collect();
    f(&mut buf);
    for (i, v) in buf.into_iter().enumerate() {
        x[i] = v;
    }
}

/// DTRMV: `x = op(a) * x` for triangular `a` (only the `uplo` triangle is read).
///
/// Purpose: Triangular matrix-vector product used by MB01TD.
/// Rationale: Loops follow reference BLAS DTRMV: no-transpose as column AXPYs, transpose as
/// column dot products, so `a` is read down contiguous columns of faer's column-major storage
/// and the rounding order matches the Fortran reference.
/// Assumptions: Like reference BLAS, a zero `x[j]` skips column `j` in the no-transpose case.
/// Constraints: Row-order traversal was up to 10.8x slower at n = 1024 (strided access).
/// Reference: plans/20261218_184054_column-order-blas-level2.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dtrmv(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, x: ColMut<'_, f64>) {
    // A strided `a` is copied once per call, not once per column.
    let owned;
    let a = if a.row_stride() == 1 {
        a
    } else {
        owned = a.to_owned();
        owned.as_ref()
    };
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    let nounit = diag == Diag::NonUnit;
    with_slice(x, |x| match (trans, uplo) {
        (Trans::No, Uplo::Upper) => {
            for j in 0..n {
                let t = x[j];
                if t != 0.0 {
                    let c = column(a, j);
                    for (xi, ai) in x[..j].iter_mut().zip(&c[..j]) {
                        *xi += t * ai;
                    }
                    if nounit {
                        x[j] *= c[j];
                    }
                }
            }
        }
        (Trans::No, Uplo::Lower) => {
            for j in (0..n).rev() {
                let t = x[j];
                if t != 0.0 {
                    let c = column(a, j);
                    for (xi, ai) in x[j + 1..].iter_mut().zip(&c[j + 1..]).rev() {
                        *xi += t * ai;
                    }
                    if nounit {
                        x[j] *= c[j];
                    }
                }
            }
        }
        (Trans::Yes, Uplo::Upper) => {
            for j in (0..n).rev() {
                let c = column(a, j);
                let mut t = x[j];
                if nounit {
                    t *= c[j];
                }
                t += super::simd::dot(&c[..j], &x[..j]);
                x[j] = t;
            }
        }
        (Trans::Yes, Uplo::Lower) => {
            for j in 0..n {
                let c = column(a, j);
                let mut t = x[j];
                if nounit {
                    t *= c[j];
                }
                t += super::simd::dot(&c[j + 1..], &x[j + 1..]);
                x[j] = t;
            }
        }
    });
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

    /// Purpose: Check every DTRMV mode against a dense product, with contiguous and strided operands.
    /// Rationale: The column-order rewrite has four loop shapes plus slice/strided paths; each needs coverage.
    /// Reference: plans/20261218_184054_column-order-blas-level2.md
    #[test]
    fn trmv_all_modes_match_dense() {
        use faer::Mat;
        let n = 7;
        let full = Mat::from_fn(n, n, |i, j| ((i * 5 + j * 3) % 7) as f64 - 3.0 + 0.25 * j as f64);
        let x0 = Col::from_fn(n, |i| if i == 2 { 0.0 } else { i as f64 - 2.5 });
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for trans in [Trans::No, Trans::Yes] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    let tri = Mat::from_fn(n, n, |i, j| {
                        let inside = if uplo == Uplo::Upper { i <= j } else { i >= j };
                        if i == j && diag == Diag::Unit { 1.0 } else if inside { full[(i, j)] } else { 0.0 }
                    });
                    let op = if trans == Trans::Yes { tri.transpose().to_owned() } else { tri.clone() };
                    let want = &op * &x0;
                    // Contiguous a and x.
                    let mut x = x0.clone();
                    dtrmv(uplo, trans, diag, full.as_ref(), x.as_mut());
                    assert!((&x - &want).norm_max() < 1e-12, "{uplo:?} {trans:?} {diag:?}");
                    // Strided a (transposed view of the transpose) and strided x (a matrix row).
                    let at = full.transpose().to_owned();
                    let mut xm = Mat::<f64>::zeros(2, n);
                    for i in 0..n {
                        xm[(1, i)] = x0[i];
                    }
                    dtrmv(uplo, trans, diag, at.transpose(), xm.as_mut().row_mut(1).transpose_mut());
                    for i in 0..n {
                        assert!((xm[(1, i)] - want[i]).abs() < 1e-12, "strided {uplo:?} {trans:?} {diag:?}");
                    }
                }
            }
        }
    }
}
