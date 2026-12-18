//! MB03MY: smallest absolute value of the elements of a vector (SSS-MB03MY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColRef;

/// MB03MY: `min_i |x(i)|`, or 0 when `x` is empty. The Fortran increment
/// INCX is expressed by passing a strided column view.
pub fn mb03my(x: ColRef<'_, f64>) -> f64 {
    if x.nrows() == 0 {
        return 0.0;
    }
    let mut m = x[0].abs();
    for i in 1..x.nrows() {
        let d = x[i].abs();
        if d < m {
            m = d;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn smallest_magnitude() {
        let x = col![3.0, -0.5, 2.0, -7.0];
        assert_eq!(mb03my(x.as_ref()), 0.5);
        assert_eq!(mb03my(x.as_ref().subrows(0, 0)), 0.0);
    }
}
