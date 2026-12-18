//! SB02OW: select a stable continuous-time generalized eigenvalue `(alphar + i alphai)/beta` (real part negative). (SSS-SB02OW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02OW: select a stable continuous-time generalized eigenvalue `(alphar + i alphai)/beta` (real part negative).
pub fn sb02ow(alphar: f64, _alphai: f64, beta: f64) -> bool {
    (alphar < 0.0 && beta > 0.0) || (alphar > 0.0 && beta < 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects() {
        assert!(sb02ow(-1.0, 0.0, 2.0));
        assert!(sb02ow(1.0, 3.0, -2.0));
        assert!(!sb02ow(1.0, 0.0, 2.0));
        assert!(!sb02ow(0.0, 1.0, 1.0));
    }
}
