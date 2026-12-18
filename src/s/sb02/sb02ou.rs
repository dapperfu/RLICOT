//! SB02OU: select an unstable continuous-time generalized eigenvalue `(alphar + i alphai)/beta` (real part positive). (SSS-SB02OU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB02OU: select an unstable continuous-time generalized eigenvalue `(alphar + i alphai)/beta` (real part positive).
pub fn sb02ou(alphar: f64, _alphai: f64, beta: f64) -> bool {
    (alphar < 0.0 && beta < 0.0) || (alphar > 0.0 && beta > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects() {
        assert!(sb02ou(1.0, 0.0, 2.0));
        assert!(sb02ou(-1.0, 3.0, -2.0));
        assert!(!sb02ou(-1.0, 0.0, 2.0));
        assert!(!sb02ou(0.0, 1.0, 1.0));
    }
}
