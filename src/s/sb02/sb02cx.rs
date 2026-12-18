//! SB02CX: select purely imaginary eigenvalues for the continuous-time
//! Riccati / H-infinity norm computation (SSS-SB02CX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::EPS;

/// SB02CX: true when the eigenvalue `reig + i*ieig` has `|reig| < 100*EPS` (EPS = DLAMCH('Epsilon')).
pub fn sb02cx(reig: f64, _ieig: f64) -> bool {
    reig.abs() < 100.0 * EPS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_near_imaginary_axis() {
        assert!(sb02cx(0.0, 1.0));
        assert!(sb02cx(1e-15, 0.0));
        assert!(!sb02cx(1e-13, 0.0));
        assert!(!sb02cx(-1.0, 2.0));
    }
}
