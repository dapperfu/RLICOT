//! LAPACK DLARTG: plane rotation with `[c s; -s c] [f; g] = [r; 0]`.
//! Follows the pre-3.10 LAPACK sign convention (c >= 0 when |f| > |g|, else r >= 0),
//! which the SLICOT example results (e.g. TG01JD.res) were generated with.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLARTG: returns `(c, s, r)` with `c*f + s*g = r`, `-s*f + c*g = 0`.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, 1.0, g)
    } else {
        let r = f.hypot(g);
        let (c, s) = (f / r, g / r);
        if f.abs() > g.abs() && c < 0.0 { (-c, -s, -r) } else { (c, s, r) }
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
