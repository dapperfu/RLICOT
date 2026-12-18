//! LAPACK DLARTG: generate a plane rotation (LAPACK 3.10 conventions).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: return `(c, s, r)` with `[c s; -s c] * [f; g] = [r; 0]`,
/// `c^2 + s^2 = 1`. `r` has the sign of `f` when `f != 0`; `c = 1, s = 0`
/// when `g = 0`; `c = 0, s = sign(g), r = |g|` when `f = 0`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, 1f64.copysign(g), g.abs())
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
    fn rotations() {
        for (f, g) in [(3.0, 4.0), (-3.0, 4.0), (3.0, -4.0), (0.0, -2.0), (5.0, 0.0), (1e-200, 1e200)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * c + s * s - 1.0).abs() < 1e-15);
            assert!((c * f + s * g - r).abs() <= 1e-15 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-15 * r.abs());
        }
        assert_eq!(dlartg(-3.0, 4.0).2, -5.0);
        assert_eq!(dlartg(0.0, -2.0), (0.0, -1.0, 2.0));
    }
}
