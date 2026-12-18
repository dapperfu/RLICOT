//! DROT: apply a plane rotation to two vectors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// Purpose: `x <- c x + s y`, `y <- c y - s x` (reference BLAS DROT).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn drot(mut x: ColMut<'_, f64>, mut y: ColMut<'_, f64>, c: f64, s: f64) {
    assert_eq!(x.nrows(), y.nrows());
    for i in 0..x.nrows() {
        let t = c * x[i] + s * y[i];
        y[i] = c * y[i] - s * x[i];
        x[i] = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn rotate() {
        let mut x = col![1.0];
        let mut y = col![2.0];
        drot(x.as_mut(), y.as_mut(), 0.0, 1.0);
        assert_eq!((x[0], y[0]), (2.0, -1.0));
    }
}
