//! MC01MD: leading coefficients of a polynomial shifted to powers of (x - alpha) (SSS-MC01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MC01MD: given `p` (coefficients of P(x) in increasing powers, degree `p.len() - 1`),
/// return `q` with the same length whose first `k` entries are the coefficients of
/// P(x) in increasing powers of (x - `alpha`). Entries `k..` hold intermediate values
/// exactly as the Fortran routine leaves them. Requires `1 <= k <= p.len()`.
///
/// Purpose: Port of SLICOT MC01MD.
/// Reference: Req: SSS-MC01MD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01md(alpha: f64, k: usize, p: &[f64]) -> Result<Vec<f64>> {
    if p.is_empty() {
        return Err(Error::IllegalArgument("DP"));
    }
    let dp = p.len() - 1;
    if k == 0 || k > dp + 1 {
        return Err(Error::IllegalArgument("K"));
    }
    let mut q = p.to_vec();
    if dp == 0 || alpha == 0.0 {
        return Ok(q);
    }
    // Repeated synthetic division (Horner), 0-based form of loops 20/40.
    for j in 0..k {
        for i in (j..dp).rev() {
            q[i] += alpha * q[i + 1];
        }
    }
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_full() {
        // P(x) = x^2 shifted by alpha = 1: 1 + 2(x-1) + (x-1)^2.
        let q = mc01md(1.0, 3, &[0.0, 0.0, 1.0]).unwrap();
        assert_eq!(q, vec![1.0, 2.0, 1.0]);
    }

    #[test]
    fn errors_and_trivial() {
        assert!(mc01md(1.0, 1, &[]).is_err());
        assert!(mc01md(1.0, 0, &[1.0]).is_err());
        assert!(mc01md(1.0, 3, &[1.0, 2.0]).is_err());
        assert_eq!(mc01md(0.0, 2, &[1.0, 2.0]).unwrap(), vec![1.0, 2.0]);
    }
}
