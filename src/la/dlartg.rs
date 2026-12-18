//! DLARTG: generate a plane rotation (LAPACK 3.10+ semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: return `(c, s, r)` with `[c s; -s c] * [f; g] = [r; 0]` and
/// `c^2 + s^2 = 1`. As in LAPACK 3.10+, `c >= 0` and `r` takes the sign of
/// `f` when `f != 0`; for `f == 0`, `c = 0`, `s = sign(g)`, `r = |g|`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, g.signum(), g.abs())
    } else {
        let d = f.hypot(g);
        let c = f.abs() / d;
        let r = d.copysign(f);
        (c, g / r, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (1e-300, -2e-300), (0.0, -2.0), (5.0, 0.0)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * f + s * g - r).abs() <= 1e-15 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-15 * r.abs());
            assert!((c * c + s * s - 1.0).abs() < 1e-15 && c >= 0.0);
        }
        assert_eq!(dlartg(-3.0, 4.0).2, -5.0);
    }
}
