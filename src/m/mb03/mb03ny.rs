//! MB03NY: smallest singular value of A - jwI (SSS-MB03NY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{c64, Mat, MatRef};

/// MB03NY: singular values of `A - j*omega*I` for square real `a`.
/// Returns `(smallest, s)` with `s` the singular values in decreasing
/// order; the smallest is 0 when N = 0. `a` is not modified (the Fortran
/// destroys it when OMEGA = 0). SVD non-convergence gives INFO = 2.
pub fn mb03ny(omega: f64, a: MatRef<'_, f64>) -> Result<(f64, Vec<f64>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if n == 0 {
        return Ok((0.0, Vec::new()));
    }
    let fail = Error::Computation { info: 2, reason: "SVD did not converge" };
    let mut s = if omega == 0.0 {
        a.singular_values().map_err(|_| fail.clone())?
    } else {
        let c = Mat::<c64>::from_fn(n, n, |i, j| {
            c64::new(a[(i, j)], if i == j { -omega } else { 0.0 })
        });
        c.singular_values().map_err(|_| fail.clone())?
    };
    s.sort_by(|x, y| y.partial_cmp(x).unwrap());
    Ok((s[n - 1], s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_shift() {
        // A = diag(3, 4): singular values of A - jwI are sqrt(d^2 + w^2).
        let a = mat![[3.0, 0.0], [0.0, 4.0]];
        let (m, s) = mb03ny(0.0, a.as_ref()).unwrap();
        assert!((m - 3.0).abs() < 1e-14 && (s[0] - 4.0).abs() < 1e-14);
        let (m, s) = mb03ny(4.0, a.as_ref()).unwrap();
        assert!((m - 5.0).abs() < 1e-13 && (s[0] - 32f64.sqrt()).abs() < 1e-13);
        assert_eq!(mb03ny(1.0, a.as_ref().submatrix(0, 0, 0, 0)).unwrap().0, 0.0);
    }
}
