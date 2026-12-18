//! MC01WD: division of a polynomial by a monic quadratic.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MC01WD: `P(x) = (x**2 + u2*x + u1) * Q(x) + q(2)*(x + u2) + q(1)`
/// for `P(x)` given in increasing powers (SSS-MC01WD).
///
/// Returns `q` of length DP+1: `q[0]`, `q[1]` are the remainder
/// coefficients q(1), q(2) and `q[2..]` is `Q(x)` in increasing powers.
/// With DP = 0, `q[0]` is the remainder and `Q(x)` is zero.
///
/// Reference: Req: SSS-MC01WD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01wd(p: &[f64], u1: f64, u2: f64) -> Result<Vec<f64>> {
    let n = p.len();
    if n == 0 {
        return Err(Error::IllegalArgument("DP"));
    }
    let mut q = vec![0.0; n];
    q[n - 1] = p[n - 1];
    if n > 1 {
        let mut b = q[n - 1];
        q[n - 2] = p[n - 2] - u2 * b;
        if n > 2 {
            let mut a = q[n - 2];
            for i in (0..n - 2).rev() {
                let c = p[i] - u2 * a - u1 * b;
                q[i] = c;
                b = a;
                a = c;
            }
        }
    }
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small() {
        assert_eq!(mc01wd(&[3.0], 1.0, 2.0).unwrap(), vec![3.0]);
        // x^2 + 2x + 1 divided by x^2 + 2x + 1: Q = 1, remainder 0
        assert_eq!(mc01wd(&[1.0, 2.0, 1.0], 1.0, 2.0).unwrap(), vec![0.0, 0.0, 1.0]);
        assert!(mc01wd(&[], 0.0, 0.0).is_err());
    }
}
