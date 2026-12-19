//! DLAPY2: sqrt(x^2 + y^2) without unnecessary overflow.

/// Purpose: Euclidean norm of two reals, needed by SG03BX.
/// Rationale: Scaling by the larger magnitude, as reference LAPACK does, avoids overflow.
/// Reference: Req: SSS-SG03BX, plans/20261218_173616_complete-slicot-port.md
pub fn dlapy2(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    let (xa, ya) = (x.abs(), y.abs());
    let w = xa.max(ya);
    let z = xa.min(ya);
    if z == 0.0 || w > f64::MAX {
        w
    } else {
        w * (1.0 + (z / w).powi(2)).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(dlapy2(0.0, 0.0), 0.0);
        assert_eq!(dlapy2(-3.0, 4.0), 5.0);
        assert!((dlapy2(1e300, 1e300) / 1e300 - 2f64.sqrt()).abs() < 1e-15);
        assert!(dlapy2(f64::NAN, 1.0).is_nan());
    }
}
