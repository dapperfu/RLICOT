//! DLARTG: generate a plane rotation with real cosine and sine (LAPACK 3.10 semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;

/// DLARTG: returns `(c, s, r)` with `[c s; -s c] [f; g] = [r; 0]`, `c >= 0`
/// when `f != 0`, and `r` carrying the sign of `f`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    let safmax = 1.0 / SAFE_MIN;
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, g.signum(), g.abs())
    } else {
        let u = SAFE_MIN.max(f.abs().max(g.abs())).min(safmax);
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let c = fs.abs() / d;
        let r = d.copysign(f);
        let s = gs / r;
        (c, s, r * u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annihilates() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (0.0, -2.0), (5.0, 0.0), (1e300, 1e300), (1e-300, 3e-300)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * f + s * g - r).abs() <= 1e-15 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-15 * r.abs());
            assert!((c * c + s * s - 1.0).abs() < 1e-15);
        }
        assert_eq!(dlartg(-3.0, 4.0).2, -5.0);
    }
}
