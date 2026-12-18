//! MB02UU: solve A x = scale * b from the MB02UV complete-pivoting LU (SSS-MB02UU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatRef;

/// MB02UU: overwrite `rhs` with `x` such that `A x = scale * rhs`, using
/// `a`, `ipiv`, `jpiv` from [`super::mb02uv`]. Returns `scale` (in (0, 1]),
/// chosen to prevent overflow.
pub fn mb02uu(a: MatRef<'_, f64>, rhs: &mut [f64], ipiv: &[usize], jpiv: &[usize]) -> Result<f64> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if rhs.len() != n {
        return Err(Error::IllegalArgument("RHS"));
    }
    let bad = |p: &[usize]| p.len() + 1 < n || p.iter().take(n.saturating_sub(1)).any(|&v| v >= n);
    if bad(ipiv) {
        return Err(Error::IllegalArgument("IPIV"));
    }
    if bad(jpiv) {
        return Err(Error::IllegalArgument("JPIV"));
    }
    if n == 0 {
        return Ok(1.0);
    }
    let eps = f64::EPSILON * 0.5;
    let smlnum = f64::MIN_POSITIVE / eps;
    for i in 0..n - 1 {
        rhs.swap(i, ipiv[i]);
    }
    for i in 0..n - 1 {
        let r = rhs[i];
        for k in i + 1..n {
            rhs[k] -= r * a[(k, i)];
        }
    }
    let factor = 2.0 * n as f64;
    let mut scale = 1.0;
    if (0..n).any(|i| (factor * smlnum) * rhs[i].abs() > a[(i, i)].abs()) {
        let mx = rhs.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        scale = (1.0 / factor) / mx;
        rhs.iter_mut().for_each(|v| *v *= scale);
    }
    for i in (0..n).rev() {
        let temp = 1.0 / a[(i, i)];
        rhs[i] *= temp;
        for j in i + 1..n {
            rhs[i] -= rhs[j] * (a[(i, j)] * temp);
        }
    }
    for i in (0..n - 1).rev() {
        rhs.swap(i, jpiv[i]);
    }
    Ok(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb02::mb02uv;
    use faer::mat;

    #[test]
    fn solves() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 10.0]];
        let x = [1.0, -2.0, 0.5];
        let mut b: Vec<f64> = (0..3).map(|i| (0..3).map(|j| a0[(i, j)] * x[j]).sum()).collect();
        let mut a = a0.clone();
        let f = mb02uv(a.as_mut()).unwrap();
        let s = mb02uu(a.as_ref(), &mut b, &f.ipiv, &f.jpiv).unwrap();
        assert_eq!(s, 1.0);
        for i in 0..3 {
            assert!((b[i] - x[i]).abs() < 1e-13);
        }
    }
}
