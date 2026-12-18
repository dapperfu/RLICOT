//! BLAS DROT: apply a plane rotation to two vectors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DROT: `[x; y] <- [c s; -s c] [x; y]` elementwise.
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
    fn rotates() {
        let mut x = col![1.0, 2.0];
        let mut y = col![3.0, 4.0];
        drot(x.as_mut(), y.as_mut(), 0.6, 0.8);
        let exp = [3.0, 4.4, 1.0, 0.8];
        let got = [x[0], x[1], y[0], y[1]];
        for k in 0..4 {
            assert!((got[k] - exp[k]).abs() < 1e-14);
        }
    }
}
