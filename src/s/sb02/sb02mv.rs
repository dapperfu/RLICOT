//! SB02MV: select a stable continuous-time eigenvalue, `reig < 0`. (SSS-SB02MV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02MV: select a stable continuous-time eigenvalue, `reig < 0`.
pub fn sb02mv(reig: f64, _ieig: f64) -> bool {
    reig < 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects() {
        assert!(sb02mv(-1.0, 5.0));
        assert!(!sb02mv(0.0, 1.0));
        assert!(!sb02mv(2.0, 0.0));
    }
}
