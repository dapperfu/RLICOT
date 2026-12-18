//! SB02MR: select unstable eigenvalues for the continuous-time Riccati
//! equation (SSS-SB02MR).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02MR: true when the eigenvalue `reig + i*ieig` has `reig >= 0`.
pub fn sb02mr(reig: f64, _ieig: f64) -> bool {
    reig >= 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_unstable() {
        assert!(sb02mr(0.0, 1.0));
        assert!(sb02mr(2.0, -1.0));
        assert!(!sb02mr(-1e-300, 0.0));
    }
}
