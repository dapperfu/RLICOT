//! MB03MD: upper bound on the L smallest singular values of a bidiagonal
//! matrix (SSS-MB03MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::{mb03my, mb03nd};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use faer::col::ColRef;

/// Result of [`mb03md`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mb03md {
    /// Computed bound: `J` has exactly `l` singular values `<= theta + tol`.
    pub theta: f64,
    /// Possibly increased L.
    pub l: usize,
    /// 1 when L was increased (coinciding singular values), else 0.
    pub iwarn: i32,
}

/// Purpose: compute `theta` such that the upper bidiagonal `J` (diagonal `q`,
/// superdiagonal `e`, squares `q2`, `e2`) has precisely `l` singular values
/// `<= theta + tol`, by bisection with Sturm counts (MB03ND).
/// `theta < 0` selects the default initial estimate. `pivmin` is not checked.
/// Reference: Req: SSS-MB03MD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb03md(
    l: usize,
    theta: f64,
    q: &[f64],
    e: &[f64],
    q2: &[f64],
    e2: &[f64],
    pivmin: f64,
    tol: f64,
    reltol: f64,
) -> Result<Mb03md> {
    let n = q.len();
    if l > n {
        return Err(Error::IllegalArgument("L"));
    }
    if q2.len() != n {
        return Err(Error::IllegalArgument("Q2"));
    }
    if n > 0 && (e.len() < n - 1 || e2.len() < n - 1) {
        return Err(Error::IllegalArgument("E"));
    }
    let mut out = Mb03md { theta, l, iwarn: 0 };
    if n == 0 {
        return Ok(out);
    }
    let mut theta = if l == 0 { 0.0 } else { theta };
    if theta < 0.0 {
        if l == 1 {
            theta = mb03my(ColRef::from_slice(q));
            if n == 1 {
                out.theta = theta;
                return Ok(out);
            }
        } else {
            theta = q[n - l].abs();
        }
    }
    out.theta = theta;
    let mut num = mb03nd(theta, q2, e2, pivmin)?;
    if num == l {
        return Ok(out);
    }
    let (mut y, mut z, mut numz);
    if num < l {
        let mut th = q[0].abs();
        z = 0.0f64;
        y = theta;
        numz = n;
        for i in 0..n - 1 {
            let h = q[i + 1].abs();
            z = (th.max(h) + e[i].abs()).max(z);
            th = h;
        }
        z += 2.0 * z.abs() * EPS * n as f64 + 2.0 * pivmin;
    } else {
        z = theta;
        y = 0.0;
        numz = num;
    }
    let mut th = theta;
    while num != l && (z - y).abs() > tol.max(pivmin).max(reltol * y.abs().max(z.abs())) {
        th = (y + z) / 2.0;
        num = mb03nd(th, q2, e2, pivmin)?;
        if num < l {
            y = th;
        } else {
            z = th;
            numz = num;
        }
    }
    if num != l {
        out.l = numz;
        out.theta = z;
        out.iwarn = 1;
    } else {
        out.theta = th;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(v: &[f64]) -> Vec<f64> {
        v.iter().map(|x| x * x).collect()
    }

    #[test]
    fn bound_counts_l_values() {
        let q = [1.0, 2.0, 3.0, 4.0, 5.0];
        let e = [2.0, 3.0, 4.0, 5.0];
        let (q2, e2) = (sq(&q), sq(&e));
        let piv = 25.0 * f64::MIN_POSITIVE;
        let r = mb03md(3, -3.0, &q, &e, &q2, &e2, piv, 0.0, 2.0 * EPS).unwrap();
        assert_eq!(r.l, 3);
        assert_eq!(mb03nd(r.theta, &q2, &e2, piv).unwrap(), 3);
        assert!((r.theta - 4.75).abs() < 1e-4);
    }

    #[test]
    fn coinciding_values_increase_l() {
        let q = [1.0, 1.0, 3.0];
        let e = [0.0, 0.0];
        let (q2, e2) = (sq(&q), sq(&e));
        let r = mb03md(1, 0.5, &q, &e, &q2, &e2, f64::MIN_POSITIVE, 1e-8, 2.0 * EPS).unwrap();
        assert_eq!((r.l, r.iwarn), (2, 1));
    }

    #[test]
    fn l_zero_and_bad_l() {
        let q = [2.0];
        let r = mb03md(0, 5.0, &q, &[], &[4.0], &[], f64::MIN_POSITIVE, 0.0, 2.0 * EPS).unwrap();
        assert_eq!(r.theta, 0.0);
        assert!(mb03md(2, 0.0, &q, &[], &[4.0], &[], 1.0, 0.0, 0.0).is_err());
    }
}
