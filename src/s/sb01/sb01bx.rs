//! SB01BX: pick the real eigenvalue or complex pair nearest a target and
//! move it to the end of the list (SSS-SB01BX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::ColMut;

/// SB01BX: with `wi == None` (`REIG = .TRUE.`), find the element of `wr`
/// nearest `xr`, move it to the last position and return `(s, p) = (λ, λ)`.
/// With `wi == Some`, `wr + i*wi` holds `n/2` conjugate pairs (pair `k` at
/// positions `2k, 2k+1`, first with positive imaginary part); the pair nearest
/// `xr + i*xi` in the 1-norm is moved to the end and `(s, p) = (2*Re, |λ|^2)`.
/// `xi` is not referenced in the real case. Earliest index wins ties.
/// Reference: Req: SSS-SB01BX, plans/20261218_173616_complete-slicot-port.md
pub fn sb01bx(
    xr: f64,
    xi: f64,
    mut wr: ColMut<'_, f64>,
    wi: Option<ColMut<'_, f64>>,
) -> Result<(f64, f64)> {
    let n = wr.nrows();
    if n == 0 {
        return Err(Error::IllegalArgument("N"));
    }
    match wi {
        None => {
            let mut jj = 0;
            let mut y = (wr[0] - xr).abs();
            for i in 1..n {
                let x = (wr[i] - xr).abs();
                if x < y {
                    y = x;
                    jj = i;
                }
            }
            let s = wr[jj];
            for i in jj..n - 1 {
                wr[i] = wr[i + 1];
            }
            wr[n - 1] = s;
            Ok((s, s))
        }
        Some(mut wi) => {
            if wi.nrows() != n || n % 2 != 0 {
                return Err(Error::IllegalArgument("WI"));
            }
            let mut jj = 0;
            let mut y = (wr[0] - xr).abs() + (wi[0] - xi).abs();
            for i in (2..n).step_by(2) {
                let x = (wr[i] - xr).abs() + (wi[i] - xi).abs();
                if x < y {
                    y = x;
                    jj = i;
                }
            }
            let (x, y) = (wr[jj], wi[jj]);
            if n - jj - 1 > 0 {
                for i in jj..n - 2 {
                    wr[i] = wr[i + 2];
                    wi[i] = wi[i + 2];
                }
                wr[n - 2] = x;
                wi[n - 2] = y;
                wr[n - 1] = x;
                wi[n - 1] = -y;
            }
            Ok((x + x, x * x + y * y))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn real_and_complex() {
        let mut wr = col![1.0, 5.0, 2.0, 7.0];
        let (s, p) = sb01bx(4.8, 99.0, wr.as_mut(), None).unwrap();
        assert_eq!((s, p), (5.0, 5.0));
        assert_eq!((wr[0], wr[1], wr[2], wr[3]), (1.0, 2.0, 7.0, 5.0));

        let mut wr = col![1.0, 1.0, 3.0, 3.0, -2.0, -2.0];
        let mut wi = col![1.0, -1.0, 2.0, -2.0, 0.5, -0.5];
        let (s, p) = sb01bx(3.1, 1.9, wr.as_mut(), Some(wi.as_mut())).unwrap();
        assert_eq!((s, p), (6.0, 13.0));
        assert_eq!((wr[0], wr[2], wr[4], wr[5]), (1.0, -2.0, 3.0, 3.0));
        assert_eq!((wi[2], wi[3], wi[4], wi[5]), (0.5, -0.5, 2.0, -2.0));
    }
}
