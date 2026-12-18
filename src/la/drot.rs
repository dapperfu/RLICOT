//! BLAS DROT: apply a plane rotation to two vectors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DROT: `[x_i; y_i] <- [c s; -s c] * [x_i; y_i]` for every `i`
/// (pass `row.transpose_mut()` for rows).
pub fn drot(mut x: ColMut<'_, f64>, mut y: ColMut<'_, f64>, c: f64, s: f64) {
    assert_eq!(x.nrows(), y.nrows());
    for i in 0..x.nrows() {
        let (xi, yi) = (x[i], y[i]);
        x[i] = c * xi + s * yi;
        y[i] = c * yi - s * xi;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn rotates() {
        let mut x = col![1.0, 0.0];
        let mut y = col![0.0, 1.0];
        drot(x.as_mut(), y.as_mut(), 0.6, 0.8);
        assert_eq!((x[0], x[1], y[0], y[1]), (0.6, 0.8, -0.8, 0.6));
    }
}
