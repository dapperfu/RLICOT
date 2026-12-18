//! DPTTRF: L*D*L' factorization of a symmetric positive definite tridiagonal matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// DPTTRF: factor the tridiagonal matrix with diagonal `d` and off-diagonal `e`
/// as `L*D*L'`. On exit `d` holds `D` and `e` the subdiagonal of the unit
/// bidiagonal `L`. Fails with INFO = k when the leading minor of order k is not
/// positive definite.
pub fn dpttrf(d: &mut [f64], e: &mut [f64]) -> Result<()> {
    let n = d.len();
    if n > 0 && e.len() < n - 1 {
        return Err(Error::IllegalArgument("E"));
    }
    for i in 0..n {
        if d[i] <= 0.0 {
            return Err(Error::Computation { info: i as i32 + 1, reason: "matrix is not positive definite" });
        }
        if i + 1 < n {
            let ei = e[i];
            e[i] = ei / d[i];
            d[i + 1] -= e[i] * ei;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factors_tridiagonal() {
        let mut d = [4.0, 4.0, 4.0];
        let mut e = [1.0, 1.0];
        dpttrf(&mut d, &mut e).unwrap();
        assert!((e[0] - 0.25).abs() < 1e-15);
        assert!((d[1] - 3.75).abs() < 1e-15);
        assert!((e[1] - 1.0 / 3.75).abs() < 1e-15);
        assert!((d[2] - (4.0 - 1.0 / 3.75)).abs() < 1e-15);
    }

    #[test]
    fn rejects_indefinite() {
        let mut d = [1.0, 1.0];
        let mut e = [2.0];
        assert!(matches!(dpttrf(&mut d, &mut e), Err(Error::Computation { info: 2, .. })));
    }
}
