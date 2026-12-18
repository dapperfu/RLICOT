//! DLARTG: generate a plane rotation (LAPACK 3.10+ convention).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: `(cs, sn, r)` with `[cs sn; -sn cs] [f; g] = [r; 0]`.
/// `cs >= 0`; `r` takes the sign of `f` when `f != 0`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, g.signum(), g.abs())
    } else {
        let d = f.hypot(g);
        let cs = f.abs() / d;
        let r = d.copysign(f);
        (cs, g / r, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (0.0, -2.0), (5.0, 0.0)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * f + s * g - r).abs() < 1e-14);
            assert!((-s * f + c * g).abs() < 1e-14);
            assert!(c >= 0.0 && (c * c + s * s - 1.0).abs() < 1e-14);
        }
    }
}
