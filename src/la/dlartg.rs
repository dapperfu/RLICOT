//! DLARTG: generate a plane rotation (LAPACK 3.10 semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;

/// Purpose: plane rotation `[c s; -s c] [f; g] = [r; 0]`, returned as `(c, s, r)`.
/// Rationale: follows reference LAPACK 3.10 DLARTG, with `r` carrying the sign of `f`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        return (0.0, g.signum(), g.abs());
    }
    let safmax = 1.0 / SAFE_MIN;
    let u = f.abs().max(g.abs()).max(SAFE_MIN).min(safmax);
    let (fs, gs) = (f / u, g / u);
    let d = (fs * fs + gs * gs).sqrt();
    let c = fs.abs() / d;
    let r = d.copysign(f);
    let s = gs / r;
    (c, s, r * u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates() {
        let (c, s, r) = dlartg(-3.0, 4.0);
        assert!((r + 5.0).abs() < 1e-14);
        assert!((c * -3.0 + s * 4.0 - r).abs() < 1e-14);
        assert!((-s * -3.0 + c * 4.0).abs() < 1e-14);
        assert_eq!(dlartg(0.0, -2.0), (0.0, -1.0, 2.0));
        assert_eq!(dlartg(2.0, 0.0), (1.0, 0.0, 2.0));
    }
}
