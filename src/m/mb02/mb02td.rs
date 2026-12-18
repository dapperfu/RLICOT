//! MB02TD: reciprocal condition number of a real Hessenberg matrix from its MB02SD factors (SSS-MB02TD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlacn2::dlacn2;
use faer::MatRef;

/// Norm used for a condition estimate (Fortran NORM = '1'/'O' or 'I').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondNorm {
    One,
    Infinity,
}

/// MB02TD: estimate `rcond = 1 / (||H|| * ||inv(H)||)` in the chosen norm,
/// given `hnorm = ||H||` of the original matrix and `h`, `ipiv` from
/// [`super::mb02sd`].
///
/// The triangular solves are plain substitutions (DLATRS without its
/// overflow-guarding scale); if a solve overflows, `rcond = 0` is returned
/// as the Fortran does when the scaled vector cannot be rescaled.
pub fn mb02td(norm: CondNorm, hnorm: f64, h: MatRef<'_, f64>, ipiv: &[usize]) -> Result<f64> {
    let n = h.nrows();
    if hnorm < 0.0 || hnorm.is_nan() {
        return Err(Error::IllegalArgument("HNORM"));
    }
    if h.ncols() != n {
        return Err(Error::IllegalArgument("H"));
    }
    if ipiv.len() < n || ipiv.iter().take(n).any(|&p| p >= n) {
        return Err(Error::IllegalArgument("IPIV"));
    }
    if n == 0 {
        return Ok(1.0);
    }
    if hnorm == 0.0 {
        return Ok(0.0);
    }
    let kase1 = if norm == CondNorm::One { 1 } else { 2 };
    let est = dlacn2(n, |kase, x| {
        if kase == kase1 {
            for j in 0..n - 1 {
                let jp = ipiv[j];
                let t = x[jp];
                if jp != j {
                    x[jp] = x[j];
                    x[j] = t;
                }
                x[j + 1] -= t * h[(j + 1, j)];
            }
            for i in (0..n).rev() {
                let mut s = x[i];
                for j in i + 1..n {
                    s -= h[(i, j)] * x[j];
                }
                x[i] = s / h[(i, i)];
            }
        } else {
            for i in 0..n {
                let mut s = x[i];
                for j in 0..i {
                    s -= h[(j, i)] * x[j];
                }
                x[i] = s / h[(i, i)];
            }
            for j in (0..n - 1).rev() {
                x[j] -= h[(j + 1, j)] * x[j + 1];
                let jp = ipiv[j];
                if jp != j {
                    x.swap(j, jp);
                }
            }
        }
        x.iter().all(|v| v.is_finite())
    });
    Ok(match est {
        Some(e) if e != 0.0 => (1.0 / e) / hnorm,
        _ => 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb02::mb02sd;
    use faer::mat;

    #[test]
    fn diagonal_is_exact() {
        let h0 = mat![[2.0, 0.0, 0.0], [0.0, -4.0, 0.0], [0.0, 0.0, 0.5]];
        let mut h = h0.clone();
        let ipiv = mb02sd(h.as_mut()).unwrap();
        let r = mb02td(CondNorm::One, 4.0, h.as_ref(), &ipiv).unwrap();
        assert!((r - 0.125).abs() < 1e-15);
        let r = mb02td(CondNorm::Infinity, 4.0, h.as_ref(), &ipiv).unwrap();
        assert!((r - 0.125).abs() < 1e-15);
        assert!(mb02td(CondNorm::One, -1.0, h.as_ref(), &ipiv).is_err());
    }
}
