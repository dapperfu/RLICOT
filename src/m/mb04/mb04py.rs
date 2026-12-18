//! MB04PY: apply an elementary reflector H = I - tau u u', u = (1; v) (SSS-MB04PY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Side;
use faer::MatMut;

/// MB04PY: overwrite `c` (m x n) with `H c` (`Side::Left`, `v` of length m-1)
/// or `c H` (`Side::Right`, `v` of length n-1), where `H = I - tau u u'`,
/// `u = (1; v)`. `tau = 0` leaves `c` unchanged. The leading 1 of `u` is
/// not stored and not multiplied (the Fortran in-line small-order code is
/// replaced by one loop with the same arithmetic per entry).
pub fn mb04py(side: Side, v: &[f64], tau: f64, mut c: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (c.nrows(), c.ncols());
    let order = match side {
        Side::Left => m,
        Side::Right => n,
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    };
    if v.len() + 1 < order {
        return Err(Error::IllegalArgument("V"));
    }
    if tau == 0.0 || m == 0 || n == 0 {
        return Ok(());
    }
    match side {
        Side::Left => {
            for j in 0..n {
                let mut sum = c[(0, j)];
                for i in 1..m {
                    sum += v[i - 1] * c[(i, j)];
                }
                c[(0, j)] -= sum * tau;
                for i in 1..m {
                    c[(i, j)] -= sum * (tau * v[i - 1]);
                }
            }
        }
        _ => {
            for i in 0..m {
                let mut sum = c[(i, 0)];
                for j in 1..n {
                    sum += v[j - 1] * c[(i, j)];
                }
                c[(i, 0)] -= sum * tau;
                for j in 1..n {
                    c[(i, j)] -= sum * (tau * v[j - 1]);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn reflector(v: &[f64], tau: f64) -> Mat<f64> {
        let k = v.len() + 1;
        let u = |i: usize| if i == 0 { 1.0 } else { v[i - 1] };
        Mat::from_fn(k, k, |i, j| f64::from(u8::from(i == j)) - tau * u(i) * u(j))
    }

    fn check(side: Side, m: usize, n: usize) {
        let k = if side == Side::Left { m } else { n };
        let v: Vec<f64> = (1..k).map(|i| 0.3 * i as f64 - 0.7).collect();
        let tau = 1.3;
        let c0 = Mat::from_fn(m, n, |i, j| (i * 7 + j * 3) as f64 % 5.0 - 2.0);
        let h = reflector(&v, tau);
        let want = if side == Side::Left { &h * &c0 } else { &c0 * &h };
        let mut c = c0.clone();
        mb04py(side, &v, tau, c.as_mut()).unwrap();
        assert!((&c - &want).norm_max() < 1e-13);
    }

    #[test]
    fn left_and_right_all_orders() {
        for k in 1..14 {
            check(Side::Left, k, 4);
            check(Side::Right, 3, k);
        }
    }

    #[test]
    fn tau_zero_and_errors() {
        let mut c = Mat::<f64>::from_fn(2, 2, |i, j| (i + j) as f64);
        let c0 = c.clone();
        mb04py(Side::Left, &[5.0], 0.0, c.as_mut()).unwrap();
        assert_eq!(c, c0);
        assert_eq!(mb04py(Side::Both, &[1.0], 1.0, c.as_mut()), Err(Error::IllegalArgument("SIDE")));
        assert_eq!(mb04py(Side::Left, &[], 1.0, c.as_mut()), Err(Error::IllegalArgument("V")));
    }
}
