//! DROT: apply a plane rotation to two vectors, plus row/column forms on one matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::simd;
use faer::{ColMut, MatMut};
use std::ops::Range;

/// Apply the rotation to two equal-length slices, elementwise.
fn rot(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
        let t = c * *xi + s * *yi;
        *yi = c * *yi - s * *xi;
        *xi = t;
    }
}

/// DROT: `x := c x + s y`, `y := c y - s x`.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn drot(x: ColMut<'_, f64>, y: ColMut<'_, f64>, c: f64, s: f64) {
    assert_eq!(x.nrows(), y.nrows());
    simd::with_col_mut(x, |xs| simd::with_col_mut(y, |ys| rot(xs, ys, c, s)));
}

/// DROT on rows `i` (as x) and `k` (as y) of `a`, over columns `cols`.
pub fn drot_rows(mut a: MatMut<'_, f64>, i: usize, k: usize, cols: Range<usize>, c: f64, s: f64) {
    for j in cols {
        let t = c * a[(i, j)] + s * a[(k, j)];
        a[(k, j)] = c * a[(k, j)] - s * a[(i, j)];
        a[(i, j)] = t;
    }
}

/// DROT on columns `j` (as x) and `k` (as y) of `a`, over rows `rows`.
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn drot_cols(a: MatMut<'_, f64>, j: usize, k: usize, rows: Range<usize>, c: f64, s: f64) {
    assert_ne!(j, k);
    let a = a.subrows_mut(rows.start, rows.len());
    let (lo, hi) = (j.min(k), j.max(k));
    let (left, right) = a.split_at_col_mut(hi);
    let (cl, ch) = (left.col_mut(lo), right.col_mut(0));
    if j < k {
        drot(cl, ch, c, s)
    } else {
        drot(ch, cl, c, s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Col};

    #[test]
    fn vectors() {
        let mut x = Col::from_fn(2, |i| [1.0, 2.0][i]);
        let mut y = Col::from_fn(2, |i| [3.0, 4.0][i]);
        drot(x.as_mut(), y.as_mut(), 0.6, 0.8);
        assert!((x[0] - 3.0).abs() < 1e-15 && (y[0] - 1.0).abs() < 1e-15);
        assert!((x[1] - 4.4).abs() < 1e-15 && (y[1] - 0.8).abs() < 1e-15);
    }

    #[test]
    fn rows_and_cols() {
        let mut a = mat![[1.0, 3.0], [2.0, 4.0]];
        drot_rows(a.as_mut(), 0, 1, 0..2, 0.0, 1.0);
        assert_eq!(a, mat![[2.0, 4.0], [-1.0, -3.0]]);
        drot_cols(a.as_mut(), 0, 1, 1..2, 0.0, 1.0);
        assert_eq!(a, mat![[2.0, 4.0], [-3.0, 1.0]]);
    }
}
