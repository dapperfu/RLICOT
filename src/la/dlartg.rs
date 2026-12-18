//! DLARTG: plane rotation generation (reference LAPACK 3.10+ semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: returns `(c, s, r)` with `[c s; -s c] [f; g] = [r; 0]` and `c^2 + s^2 = 1`.
/// `g == 0` gives `c = 1, s = 0, r = f`; `f == 0` gives `c = 0, s = sign(g), r = |g|`;
/// otherwise `r` carries the sign of `f` and `c > 0`.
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
    fn annihilates_g() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (1e-300, -2e-300), (5.0, 0.0), (0.0, -2.0)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * c + s * s - 1.0).abs() < 1e-15);
            assert!((c * f + s * g - r).abs() <= 1e-15 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-15 * r.abs());
        }
        assert_eq!(dlartg(-3.0, 4.0), (0.6, -0.8, -5.0));
        assert_eq!(dlartg(0.0, -2.0), (0.0, -1.0, 2.0));
    }
}
