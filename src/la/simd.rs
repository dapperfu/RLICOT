//! Slice kernels written so LLVM vectorizes them on the default target.
//! Elementwise kernels round exactly like the scalar loops they replace;
//! `dot` sums in four interleaved lanes, so it reorders the reduction.
//! Reference: plans/20261219_184953_simd-vectorization.md

use faer::{ColMut, ColRef, MatMut, MatRef};
use std::borrow::Cow;

/// Number of independent accumulators in `dot`.
const LANES: usize = 8;

/// `x^T y` with `LANES` interleaved partial sums combined pairwise.
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut acc = [0.0; LANES];
    let (xc, xr) = x.split_at(x.len() - x.len() % LANES);
    let (yc, yr) = y.split_at(xc.len());
    for (a, b) in xc.chunks_exact(LANES).zip(yc.chunks_exact(LANES)) {
        for k in 0..LANES {
            acc[k] += a[k] * b[k];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (a, b) in xr.iter().zip(yr) {
        s += a * b;
    }
    s
}

/// `y += alpha * x`, elementwise.
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

/// `x *= alpha`, elementwise.
pub fn scal(alpha: f64, x: &mut [f64]) {
    for xi in x {
        *xi *= alpha;
    }
}

/// Contiguous view of a column: borrowed when unit-stride, else copied.
pub fn col_slice<'a>(x: ColRef<'a, f64>) -> Cow<'a, [f64]> {
    match x.try_as_col_major() {
        Some(c) => Cow::Borrowed(c.as_slice()),
        None => Cow::Owned(x.iter().copied().collect()),
    }
}

/// Column `j` of `a` as a contiguous slice (borrowed when unit-stride).
pub fn mat_col<'a>(a: MatRef<'a, f64>, j: usize) -> Cow<'a, [f64]> {
    col_slice(a.col(j))
}

/// Run `f` on `x` as a mutable slice, through a buffer when strided.
pub fn with_col_mut<R>(mut x: ColMut<'_, f64>, f: impl FnOnce(&mut [f64]) -> R) -> R {
    if let Some(s) = x.as_mut().try_as_col_major_mut() {
        return f(s.as_slice_mut());
    }
    let mut buf: Vec<f64> = x.as_ref().iter().copied().collect();
    let r = f(&mut buf);
    for (i, v) in buf.into_iter().enumerate() {
        x[i] = v;
    }
    r
}

/// Run `f` on column `j` of `a` as a mutable slice.
pub fn with_mat_col<R>(a: MatMut<'_, f64>, j: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    with_col_mut(a.col_mut(j), f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_scalar_within_rounding() {
        for n in [0, 1, 7, 8, 9, 33, 100] {
            let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
            let y: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).cos()).collect();
            let r: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            assert!((dot(&x, &y) - r).abs() <= 1e-14 * (n as f64 + 1.0));
        }
    }

    #[test]
    fn axpy_and_scal_are_elementwise() {
        let x = [1.0, 2.0, 3.0];
        let mut y = [1.0, 1.0, 1.0];
        axpy(2.0, &x, &mut y);
        assert_eq!(y, [3.0, 5.0, 7.0]);
        scal(0.5, &mut y);
        assert_eq!(y, [1.5, 2.5, 3.5]);
    }
}
