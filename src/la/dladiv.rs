//! DLADIV: real-arithmetic complex division (a + ib) / (c + id).

/// Purpose: Complex quotient p + iq = (a + ib) / (c + id), needed by DE01OD and DE01PD.
/// Rationale: Smith's algorithm, as in reference LAPACK 3.2 DLADIV, avoids overflow in c^2 + d^2.
/// Reference: Req: SSS-DE01OD, SSS-DE01PD, plans/20261218_173616_complete-slicot-port.md
pub fn dladiv(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    if d.abs() < c.abs() {
        let e = d / c;
        let f = c + d * e;
        ((a + b * e) / f, (b - a * e) / f)
    } else {
        let e = c / d;
        let f = d + c * e;
        ((b + a * e) / f, (-a + b * e) / f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotients() {
        // (1 + 2i) / (3 + 4i) = (11 + 2i) / 25
        let (p, q) = dladiv(1.0, 2.0, 3.0, 4.0);
        assert!((p - 0.44).abs() < 1e-15 && (q - 0.08).abs() < 1e-15);
        let (p, q) = dladiv(2.0, -6.0, 2.0, 0.0);
        assert!((p - 1.0).abs() < 1e-15 && (q + 3.0).abs() < 1e-15);
        let (p, q) = dladiv(1e300, 1e300, 1e300, 1e300);
        assert!((p - 1.0).abs() < 1e-15 && q.abs() < 1e-15);
    }

    #[test]
    fn divides_by_imaginary() {
        let (p, q) = dladiv(2.0, 0.0, 0.0, 1.0);
        assert!(p.abs() < 1e-15 && (q + 2.0).abs() < 1e-15);
    }
}
