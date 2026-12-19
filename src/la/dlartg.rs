//! LAPACK DLARTG: plane rotation with `[c s; -s c] [f; g] = [r; 0]`.
//! Follows the LAPACK 3.10+ algorithm (`r` has the sign of `f`; `sqrt(f*f + g*g)`
//! with scaling outside `[sqrt(safmin), sqrt(safmax/2)]`), so rounding matches the
//! reference LAPACK; `hypot` rounds differently, which MB04YD amplifies.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: returns `(c, s, r)` with `c*f + s*g = r`, `-s*f + c*g = 0`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, g.signum(), g.abs())
    } else {
        let safmin = f64::MIN_POSITIVE;
        let safmax = 1.0 / safmin;
        let rtmin = safmin.sqrt();
        let rtmax = (safmax / 2.0).sqrt();
        let (f1, g1) = (f.abs(), g.abs());
        if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
            let d = (f * f + g * g).sqrt();
            let r = d.copysign(f);
            (f1 / d, g / r, r)
        } else {
            let u = safmax.min(safmin.max(f1).max(g1));
            let (fs, gs) = (f / u, g / u);
            let d = (fs * fs + gs * gs).sqrt();
            let r = d.copysign(f);
            (fs.abs() / d, gs / r, r * u)
        }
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
