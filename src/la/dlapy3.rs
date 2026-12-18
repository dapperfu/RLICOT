//! DLAPY3: sqrt(x^2 + y^2 + z^2) without unnecessary overflow.

/// Purpose: Euclidean norm of three reals, needed by SB03OV.
/// Rationale: Scaling by the largest magnitude, as reference LAPACK does, avoids overflow.
/// Reference: Req: SSS-SB03OV, plans/20261218_173616_complete-slicot-port.md
pub fn dlapy3(x: f64, y: f64, z: f64) -> f64 {
    let (xa, ya, za) = (x.abs(), y.abs(), z.abs());
    let w = xa.max(ya).max(za);
    if w == 0.0 || w > f64::MAX {
        // W can be zero for max(0,nan,0); adding the entries propagates NaN.
        return xa + ya + za;
    }
    w * ((xa / w).powi(2) + (ya / w).powi(2) + (za / w).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(dlapy3(0.0, 0.0, 0.0), 0.0);
        assert!((dlapy3(1.0, 2.0, 2.0) - 3.0).abs() < 1e-15);
        assert!((dlapy3(1e300, 1e300, 0.0) / 1e300 - 2f64.sqrt()).abs() < 1e-15);
        assert!(dlapy3(f64::NAN, 1.0, 0.0).is_nan());
    }
}
