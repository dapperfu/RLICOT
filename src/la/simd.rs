//! Slice kernels written so LLVM vectorizes them on the default target.
//! Elementwise kernels round exactly like the scalar loops they replace;
//! `dot` sums in four interleaved lanes, so it reorders the reduction.
//! Reference: plans/20261219_184953_simd-vectorization.md

use faer::{ColMut, ColRef, MatMut, MatRef};
use std::borrow::Cow;

/// Number of independent accumulators in `dot`.
const LANES: usize = 8;

/// `x^T y` with `LANES` interleaved partial sums combined pairwise.
/// Below `LANES` elements it is a plain sequential loop (the same sum the
/// lane code gives there), so short vectors skip the lane setup.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.len() < LANES {
        let mut s = 0.0;
        for (a, b) in x.iter().zip(y) {
            s += a * b;
        }
        return s;
    }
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
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

/// `x *= alpha`, elementwise.
#[inline]
pub fn scal(alpha: f64, x: &mut [f64]) {
    for xi in x {
        *xi *= alpha;
    }
}

/// `x^T y` over faer columns.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn dot_col(x: ColRef<'_, f64>, y: ColRef<'_, f64>) -> f64 {
    assert_eq!(x.nrows(), y.nrows());
    if let (Some(a), Some(b)) = (x.try_as_col_major(), y.try_as_col_major()) {
        return dot(a.as_slice(), b.as_slice());
    }
    let mut s = 0.0;
    for i in 0..x.nrows() {
        s += x[i] * y[i];
    }
    s
}

/// `y += alpha * x` over faer columns.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn axpy_col(alpha: f64, x: ColRef<'_, f64>, mut y: ColMut<'_, f64>) {
    assert_eq!(x.nrows(), y.nrows());
    if let Some(a) = x.try_as_col_major() {
        if let Some(b) = y.as_mut().try_as_col_major_mut() {
            return axpy(alpha, a.as_slice(), b.as_slice_mut());
        }
    }
    for i in 0..x.nrows() {
        y[i] += alpha * x[i];
    }
}

/// `y += alpha * x` with a slice `x` and a faer column `y`.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn axpy_to_col(alpha: f64, x: &[f64], mut y: ColMut<'_, f64>) {
    assert_eq!(x.len(), y.nrows());
    if let Some(b) = y.as_mut().try_as_col_major_mut() {
        return axpy(alpha, x, b.as_slice_mut());
    }
    for (i, xi) in x.iter().enumerate() {
        y[i] += alpha * xi;
    }
}

/// `w += alpha * x` with a faer column `x` and a slice `w`.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn axpy_from_col(alpha: f64, x: ColRef<'_, f64>, w: &mut [f64]) {
    assert_eq!(x.nrows(), w.len());
    if let Some(a) = x.try_as_col_major() {
        return axpy(alpha, a.as_slice(), w);
    }
    for (i, wi) in w.iter_mut().enumerate() {
        *wi += alpha * x[i];
    }
}

/// `x^T w` with a faer column `x` and a slice `w`.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn dot_col_slice(x: ColRef<'_, f64>, w: &[f64]) -> f64 {
    assert_eq!(x.nrows(), w.len());
    if let Some(a) = x.try_as_col_major() {
        return dot(a.as_slice(), w);
    }
    let mut s = 0.0;
    for (i, wi) in w.iter().enumerate() {
        s += x[i] * wi;
    }
    s
}

/// `x *= alpha` over a faer column.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn scal_col(alpha: f64, mut x: ColMut<'_, f64>) {
    if let Some(a) = x.as_mut().try_as_col_major_mut() {
        return scal(alpha, a.as_slice_mut());
    }
    for i in 0..x.nrows() {
        x[i] *= alpha;
    }
}

/// Apply `f(x_i, y_i)` to each element pair of two columns, in place.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn zip_col(mut x: ColMut<'_, f64>, mut y: ColMut<'_, f64>, mut f: impl FnMut(&mut f64, &mut f64)) {
    assert_eq!(x.nrows(), y.nrows());
    if let Some(a) = x.as_mut().try_as_col_major_mut() {
        if let Some(b) = y.as_mut().try_as_col_major_mut() {
            for (xi, yi) in a.as_slice_mut().iter_mut().zip(b.as_slice_mut()) {
                f(xi, yi);
            }
            return;
        }
    }
    for i in 0..x.nrows() {
        let (mut xi, mut yi) = (x[i], y[i]);
        f(&mut xi, &mut yi);
        x[i] = xi;
        y[i] = yi;
    }
}

/// Zeroed scratch of length `n`: on the stack up to 16, else on the heap.
/// Rationale: unit-stride views use the slice kernels; strided views run in place with no buffer.
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
#[inline]
pub fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    if n <= 16 {
        let mut s = [0.0; 16];
        f(&mut s[..n])
    } else {
        f(&mut vec![0.0; n])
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
