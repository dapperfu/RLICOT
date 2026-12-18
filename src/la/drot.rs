//! DROT: apply a plane rotation to two vectors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DROT: `(x, y) := (c x + s y, c y - s x)` elementwise.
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
        let mut x = col![1.0, 2.0];
        let mut y = col![3.0, 4.0];
        drot(x.as_mut(), y.as_mut(), 0.6, 0.8);
        assert_eq!(x, col![0.6 + 2.4, 1.2 + 3.2]);
        assert_eq!(y, col![1.8 - 0.8, 2.4 - 1.6]);
    }
}
