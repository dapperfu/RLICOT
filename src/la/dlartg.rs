//! LAPACK DLARTG: generate a plane rotation (LAPACK 3.10+ algorithm).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: return `(c, s, r)` with `[c s; -s c] [f; g] = [r; 0]`,
/// `c >= 0` when `f != 0`, and `r` carrying the sign of `f`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    let safmin = f64::MIN_POSITIVE;
    let safmax = 1.0 / safmin;
    let rtmin = safmin.sqrt();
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
    fn annihilates_second_component() {
        for &(f, g) in &[(3.0, 4.0), (-3.0, 4.0), (0.0, -2.0), (5.0, 0.0), (1e300, 1e300), (1e-300, -1e-300)] {
            let (c, s, r) = dlartg(f, g);
            assert!((c * f + s * g - r).abs() <= 1e-14 * r.abs());
            assert!((-s * f + c * g).abs() <= 1e-14 * r.abs());
            assert!((c * c + s * s - 1.0).abs() < 1e-14);
        }
        assert_eq!(dlartg(-3.0, 4.0), (0.6, -0.8, -5.0));
    }
}
