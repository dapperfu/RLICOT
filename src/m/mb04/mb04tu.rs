//! MB04TU: apply a row-permuted Givens rotation to two vectors (SSS-MB04TU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// MB04TU: for each i, `y_i := c x_i + s y_i` and `x_i := c y_i - s x_i`
/// (old values on the right), i.e. DROT followed by swapping `x` and `y`.
/// Fortran negative increments correspond to passing reversed views.
pub fn mb04tu(x: ColMut<'_, f64>, y: ColMut<'_, f64>, c: f64, s: f64) {
    assert_eq!(x.nrows(), y.nrows());
    // Reference: plans/20261219_184953_simd-vectorization.md
    crate::la::simd::with_col_mut(x, |xs| {
        crate::la::simd::with_col_mut(y, |ys| {
            for (xi, yi) in xs.iter_mut().zip(ys.iter_mut()) {
                let t = c * *yi - s * *xi;
                *yi = c * *xi + s * *yi;
                *xi = t;
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Col;

    #[test]
    fn rotate_and_swap() {
        let mut x = Col::from_fn(2, |i| [1.0, 2.0][i]);
        let mut y = Col::from_fn(2, |i| [3.0, 4.0][i]);
        mb04tu(x.as_mut(), y.as_mut(), 0.6, 0.8);
        assert!((y[0] - 3.0).abs() < 1e-15 && (x[0] - 1.0).abs() < 1e-15);
        assert!((y[1] - 4.4).abs() < 1e-15 && (x[1] - 0.8).abs() < 1e-15);
    }
}
