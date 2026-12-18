//! SB02OV: select an unstable discrete-time generalized eigenvalue, `|alphar + i alphai| >= |beta|`. (SSS-SB02OV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02OV: select an unstable discrete-time generalized eigenvalue, `|alphar + i alphai| >= |beta|`.
pub fn sb02ov(alphar: f64, alphai: f64, beta: f64) -> bool {
    alphar.hypot(alphai) >= beta.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects() {
        assert!(sb02ov(0.6, 0.8, -1.0));
        assert!(!sb02ov(0.5, 0.0, 1.0));
        assert!(sb02ov(1.0, 0.0, 0.0));
    }
}
