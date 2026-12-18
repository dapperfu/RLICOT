//! LAPACK DLARTG (3.10+ semantics): generate a plane rotation.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;

/// DLARTG: return `(c, s, r)` with `[c s; -s c] * [f; g] = [r; 0]`,
/// `c >= 0` and `r` carrying the sign of `f` (LAPACK 3.10+ convention).
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    let safmax = 1.0 / SAFE_MIN;
    let rtmin = SAFE_MIN.sqrt();
    let rtmax = (safmax / 2.0).sqrt();
    let (f1, g1) = (f.abs(), g.abs());
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, 1.0f64.copysign(g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = d.copysign(f);
        (f1 / d, g / r, r)
    } else {
        let u = SAFE_MIN.max(f1).max(g1).min(safmax);
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let r = d.copysign(f);
        (fs.abs() / d, gs / r, r * u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annihilates_g() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (0.0, -2.0), (5.0, 0.0), (1e300, 1e300), (1e-300, -3e-300)] {
            let (c, s, r) = dlartg(f, g);
            assert!(c >= 0.0);
            assert!(((c * c + s * s) - 1.0).abs() < 1e-15);
            let scale = f.abs().max(g.abs());
            assert!((c * f + s * g - r).abs() <= 1e-15 * scale);
            assert!((-s * f + c * g).abs() <= 1e-15 * scale);
        }
        assert_eq!(dlartg(-3.0, 4.0).2, -5.0);
    }
}
