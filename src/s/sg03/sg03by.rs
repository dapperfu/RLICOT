//! SG03BY: complex Givens rotation in real arithmetic (SSS-SG03BY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// Result of [`sg03by`]: `(cr, ci, sr, si, z)` with
/// `( conj(c)  conj(s) ) ( x )   ( z )`
/// `(   -s        c    ) ( y ) = ( 0 )`, `c = cr + i ci`, `s = sr + i si`,
/// with real `z >= 0`.
pub type Sg03byRot = (f64, f64, f64, f64, f64);

/// SG03BY: compute the parameters of the complex Givens rotation that
/// annihilates `y = yr + i yi` against `x = xr + i xi`, avoiding overflow.
/// Returns `(cr, ci, sr, si, z)`; when `x = y = 0`, `c = 1`, `s = 0`, `z = 0`.
pub fn sg03by(xr: f64, xi: f64, yr: f64, yi: f64) -> Sg03byRot {
    let z = xr.abs().max(xi.abs()).max(yr.abs()).max(yi.abs());
    if z == 0.0 {
        return (1.0, 0.0, 0.0, 0.0, 0.0);
    }
    let z = z * ((xr / z).powi(2) + (xi / z).powi(2) + (yr / z).powi(2) + (yi / z).powi(2)).sqrt();
    (xr / z, xi / z, yr / z, yi / z, z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_input() {
        assert_eq!(sg03by(0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn annihilates_y() {
        let (xr, xi, yr, yi) = (3.0, -1.0, 2.0, 5.0);
        let (cr, ci, sr, si, z) = sg03by(xr, xi, yr, yi);
        assert!((z - 39f64.sqrt()).abs() < 1e-14);
        // -s*x + c*y = 0
        let re = -(sr * xr - si * xi) + (cr * yr - ci * yi);
        let im = -(sr * xi + si * xr) + (cr * yi + ci * yr);
        assert!(re.abs() < 1e-14 && im.abs() < 1e-14);
        // conj(c)*x + conj(s)*y = z (real)
        let re = cr * xr + ci * xi + sr * yr + si * yi;
        let im = cr * xi - ci * xr + sr * yi - si * yr;
        assert!((re - z).abs() < 1e-13 && im.abs() < 1e-14);
    }

    #[test]
    fn no_overflow() {
        let (cr, _, sr, _, z) = sg03by(1e300, 0.0, 1e300, 0.0);
        assert!(z.is_finite());
        assert!((cr - sr).abs() < 1e-15);
    }
}
