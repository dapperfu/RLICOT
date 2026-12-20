//! SB02MS: select unstable eigenvalues for the discrete-time Riccati
//! equation (SSS-SB02MS).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02MS: true when the eigenvalue `reig + i*ieig` has modulus `>= 1`.
/// Purpose: Select unstable discrete-time eigenvalues exactly as SB02MS.f does.
/// Rationale: DLAPY2, not f64::hypot: they round differently on the unit circle, which flips the selection.
/// Reference: Req: SSS-SB02MS, plans/20261219_211924_check-known-mismatches.md
pub fn sb02ms(reig: f64, ieig: f64) -> bool {
    crate::la::dlapy2::dlapy2(reig, ieig) >= 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_outside_unit_disk() {
        assert!(sb02ms(1.0, 0.0));
        assert!(sb02ms(0.6, 0.8 + 1e-15));
        assert!(!sb02ms(0.5, 0.5));
        assert!(sb02ms(-3.0, 0.0));
    }
}
