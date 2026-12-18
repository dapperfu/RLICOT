//! DLARTG: plane rotation with the sign conventions of reference LAPACK 3.10+.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: `(c, s, r)` with `[c s; -s c] * [f; g] = [r; 0]`, `c >= 0` when
/// `f != 0`, and `r` carrying the sign of `f`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, 1.0f64.copysign(g), g.abs())
    } else {
        let d = f.hypot(g);
        let r = d.copysign(f);
        (f.abs() / d, g / r, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annihilates() {
        for (f, g) in [(3.0, 4.0), (-3.0, 4.0), (3.0, -4.0), (0.0, -2.0), (5.0, 0.0), (1e300, 1e300)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * f + s * g - r).abs() <= 1e-15 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-15 * r.abs());
            assert!((c * c + s * s - 1.0).abs() < 1e-15);
            if f != 0.0 {
                assert!(c > 0.0 && r.signum() == f.signum());
            }
        }
    }
}
