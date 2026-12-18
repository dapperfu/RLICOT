//! SB02MW: select a stable discrete-time eigenvalue, `|reig + i ieig| < 1`. (SSS-SB02MW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02MW: select a stable discrete-time eigenvalue, `|reig + i ieig| < 1`.
pub fn sb02mw(reig: f64, ieig: f64) -> bool {
    reig.hypot(ieig) < 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects() {
        assert!(sb02mw(0.6, 0.7));
        assert!(!sb02mw(0.6, 0.8));
        assert!(!sb02mw(-2.0, 0.0));
    }
}
