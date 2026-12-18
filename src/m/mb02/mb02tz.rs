//! MB02TZ: reciprocal condition number of a complex Hessenberg matrix from its MB02SZ factors (SSS-MB02TZ).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::CondNorm;
use crate::error::{Error, Result};
use crate::la::zlacn2::zlacn2;
use faer::{c64, MatRef};

/// MB02TZ: complex counterpart of [`super::mb02td`]; `hnorm` is the norm
/// of the original matrix, `h`, `ipiv` come from [`super::mb02sz`].
/// Triangular solves are plain substitutions (ZLATRS without scaling); an
/// overflow gives `rcond = 0`.
pub fn mb02tz(norm: CondNorm, hnorm: f64, h: MatRef<'_, c64>, ipiv: &[usize]) -> Result<f64> {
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
    let est = zlacn2(n, |kase, x| {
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
                    s -= h[(j, i)].conj() * x[j];
                }
                x[i] = s / h[(i, i)].conj();
            }
            for j in (0..n - 1).rev() {
                let v = x[j + 1];
                x[j] -= h[(j + 1, j)].conj() * v;
                let jp = ipiv[j];
                if jp != j {
                    x.swap(j, jp);
                }
            }
        }
        x.iter().all(|v| v.re.is_finite() && v.im.is_finite())
    });
    Ok(match est {
        Some(e) if e != 0.0 => (1.0 / e) / hnorm,
        _ => 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb02::mb02sz;
    use faer::Mat;

    #[test]
    fn diagonal_is_exact() {
        let d = [c64::new(0.0, 2.0), c64::new(-4.0, 0.0), c64::new(0.3, 0.4)];
        let mut h = Mat::from_fn(3, 3, |i, j| if i == j { d[i] } else { c64::new(0.0, 0.0) });
        let ipiv = mb02sz(h.as_mut()).unwrap();
        for norm in [CondNorm::One, CondNorm::Infinity] {
            let r = mb02tz(norm, 4.0, h.as_ref(), &ipiv).unwrap();
            assert!((r - 0.125).abs() < 1e-14);
        }
    }
}
