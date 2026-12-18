//! MA01: complex scalar arithmetic in real arithmetic.
//! Reference: plans/20261218_165926_crate-setup-aux-and-ma-routines.md

/// MA01AD: complex square root `(yr, yi)` of `xr + i*xi`, with `yr >= 0`
/// and `sign(yi) == sign(xi)` (SSS-MA01AD).
pub fn ma01ad(xr: f64, xi: f64) -> (f64, f64) {
    let mut s = (0.5 * (xr.hypot(xi) + xr.abs())).sqrt();
    let mut yr = 0.0;
    if xr >= 0.0 {
        yr = s;
    }
    if xi < 0.0 {
        s = -s;
    }
    let yi;
    if xr <= 0.0 {
        yi = s;
        if xr < 0.0 {
            yr = 0.5 * (xi / s);
        }
    } else {
        yi = 0.5 * (xi / yr);
    }
    (yr, yi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-14 && (a.1 - b.1).abs() < 1e-14
    }

    #[test]
    fn roots() {
        assert!(close(ma01ad(0.0, 0.0), (0.0, 0.0)));
        assert!(close(ma01ad(4.0, 0.0), (2.0, 0.0)));
        assert!(close(ma01ad(-4.0, 0.0), (0.0, 2.0)));
        assert!(close(ma01ad(3.0, 4.0), (2.0, 1.0)));
        assert!(close(ma01ad(3.0, -4.0), (2.0, -1.0)));
        assert!(close(ma01ad(-3.0, 4.0), (1.0, 2.0)));
        assert!(close(ma01ad(-3.0, -4.0), (1.0, -2.0)));
    }
}
