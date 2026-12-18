//! DLARTG: generate a plane rotation (LAPACK 3.10+ semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;

/// Purpose: Return `(c, s, r)` with `[c s; -s c] [f; g] = [r; 0]`.
/// Rationale: Follows the LAPACK 3.10 algorithm (r has the sign of f, c >= 0)
/// because SLICOT outputs that accumulate rotations depend on these signs.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    let safmin = SAFE_MIN;
    let safmax = 1.0 / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / 2.0).sqrt();
    let (f1, g1) = (f.abs(), g.abs());
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, 1f64.copysign(g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = d.copysign(f);
        (f1 / d, g / r, r)
    } else {
        let u = safmin.max(f1).max(g1).min(safmax);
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
    fn rotation_zeroes_g() {
        for (f, g) in [(3.0, 4.0), (-3.0, 4.0), (0.0, -2.0), (5.0, 0.0), (1e-300, 1e-300)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * c + s * s - 1.0).abs() < 1e-15);
            assert!((c * f + s * g - r).abs() <= 1e-15 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-15 * r.abs());
            assert!(c >= 0.0);
        }
    }
}
