//! DROT: apply a plane rotation to two vectors, plus row/column forms on one matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{ColMut, MatMut};
use std::ops::Range;

/// DROT: `x := c x + s y`, `y := c y - s x`.
pub fn drot(mut x: ColMut<'_, f64>, mut y: ColMut<'_, f64>, c: f64, s: f64) {
    assert_eq!(x.nrows(), y.nrows());
    for i in 0..x.nrows() {
        let t = c * x[i] + s * y[i];
        y[i] = c * y[i] - s * x[i];
        x[i] = t;
    }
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
pub fn drot_cols(mut a: MatMut<'_, f64>, j: usize, k: usize, rows: Range<usize>, c: f64, s: f64) {
    for i in rows {
        let t = c * a[(i, j)] + s * a[(i, k)];
        a[(i, k)] = c * a[(i, k)] - s * a[(i, j)];
        a[(i, j)] = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Col, mat};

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
