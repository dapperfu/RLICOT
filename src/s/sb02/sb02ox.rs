//! SB02OX: select a stable discrete-time generalized eigenvalue, `|alphar + i alphai| < |beta|`. (SSS-SB02OX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02OX: select a stable discrete-time generalized eigenvalue, `|alphar + i alphai| < |beta|`.
pub fn sb02ox(alphar: f64, alphai: f64, beta: f64) -> bool {
    alphar.hypot(alphai) < beta.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects() {
        assert!(sb02ox(0.3, 0.4, -1.0));
        assert!(!sb02ox(0.6, 0.8, 1.0));
        assert!(!sb02ox(1.0, 0.0, 0.0));
    }
}
