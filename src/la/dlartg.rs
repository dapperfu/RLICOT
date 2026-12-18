//! LAPACK DLARTG: plane rotation with `[c s; -s c] [f; g] = [r; 0]`.
//! Follows the LAPACK 3.10 sign convention (`r` has the sign of `f`).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: returns `(c, s, r)` with `c*f + s*g = r`, `-s*f + c*g = 0`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, g.signum(), g.abs())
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
    fn annihilates_g() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (0.0, -2.0), (5.0, 0.0), (-1e-3, 7.0)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * f + s * g - r).abs() < 1e-14);
            assert!((-s * f + c * g).abs() < 1e-14);
            assert!((c * c + s * s - 1.0).abs() < 1e-14);
        }
    }
}
