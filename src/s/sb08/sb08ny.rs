//! SB08NY: coefficients of B(z) = A(1/z) * A(z) and their accuracy bound (SSS-SB08NY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::EPS;

/// SB08NY: for `a` holding the DA+1 coefficients of A(z) in increasing
/// powers of z, returns the DA+1 coefficients of B(z) = A(1/z) * A(z),
/// `b[i] = sum_k a[k] * a[k+i]`, and EPSB = 3 * eps * b[0].
pub fn sb08ny(a: &[f64]) -> (Vec<f64>, f64) {
    let n = a.len();
    let b: Vec<f64> = (0..n)
        .map(|i| (0..n - i).map(|k| a[k] * a[k + i]).sum())
        .collect();
    let epsb = if n > 0 { 3.0 * EPS * b[0] } else { 0.0 };
    (b, epsb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autocorrelation() {
        let (b, epsb) = sb08ny(&[1.0, 2.0, 3.0]);
        assert_eq!(b, vec![14.0, 8.0, 3.0]);
        assert_eq!(epsb, 3.0 * EPS * 14.0);
        let (b, _) = sb08ny(&[-2.0]);
        assert_eq!(b, vec![4.0]);
    }
}
