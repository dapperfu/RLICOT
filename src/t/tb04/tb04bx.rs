//! TB04BX: gain of a SISO system from its Hessenberg realization, poles and zeros (SSS-TB04BX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb02::{mb02rd, mb02sd};
use crate::types::Trans;
use faer::MatMut;

/// TB04BX: return the gain
/// `g = (c (S0 I - A)^-1 b + d) prod(S0 - p_i) / prod(S0 - z_i)`
/// of the SISO system `(A, b, c, d)`, with `A` (`ip x ip`) upper Hessenberg
/// (entries below the subdiagonal are not referenced), poles `pr + j pi`
/// (`ip` of them) and zeros `zr + j zi` (`iz = zr.len()`), complex pairs
/// stored consecutively. S0 is chosen larger than every pole and zero.
///
/// On exit `a` holds the MB02SD LU factors of `A - S0 I` and `b` the
/// solution of `(A - S0 I) x = b`.
/// Reference: Req: SSS-TB04BX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb04bx(
    mut a: MatMut<'_, f64>,
    b: &mut [f64],
    c: &[f64],
    d: f64,
    pr: &[f64],
    pi: &[f64],
    zr: &[f64],
    zi: &[f64],
) -> Result<f64> {
    let ip = a.nrows();
    let iz = zr.len();
    if a.ncols() != ip {
        return Err(Error::IllegalArgument("A"));
    }
    if b.len() < ip || c.len() < ip || pr.len() < ip || pi.len() < ip {
        return Err(Error::IllegalArgument("B"));
    }
    if zi.len() < iz {
        return Err(Error::IllegalArgument("ZI"));
    }
    if ip == 0 {
        return Ok(0.0);
    }
    let size = |re: f64, im: f64| if im != 0.0 { re.abs() + im.abs() } else { re.abs() };
    let mut s0 = 0.0f64;
    for i in 0..ip {
        s0 = s0.max(size(pr[i], pi[i]));
    }
    for i in 0..iz {
        s0 = s0.max(size(zr[i], zi[i]));
    }
    s0 = 2.0 * s0 + 0.1;
    if s0 <= 1.0 {
        s0 = 1.1;
    }
    for i in 0..ip {
        a[(i, i)] -= s0;
    }
    let ipiv = mb02sd(a.as_mut())?;
    let mut x = faer::Mat::from_fn(ip, 1, |i, _| b[i]);
    mb02rd(Trans::No, a.as_ref(), &ipiv, x.as_mut())?;
    for i in 0..ip {
        b[i] = x[(i, 0)];
    }
    let mut gain = d - (0..ip).map(|i| c[i] * b[i]).sum::<f64>();
    let mut i = 0;
    while i < ip {
        if pi[i] == 0.0 {
            gain *= s0 - pr[i];
            i += 1;
        } else {
            gain *= s0 * (s0 - 2.0 * pr[i]) + pr[i] * pr[i] + pi[i] * pi[i];
            i += 2;
        }
    }
    let mut i = 0;
    while i < iz {
        if zi[i] == 0.0 {
            gain /= s0 - zr[i];
            i += 1;
        } else {
            gain /= s0 * (s0 - 2.0 * zr[i]) + zr[i] * zr[i] + zi[i] * zi[i];
            i += 2;
        }
    }
    Ok(gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn gain_of_known_system() {
        // G(s) = 3 (s + 1) / ((s + 2)(s + 3)): companion-like Hessenberg realization.
        // A = [[-5, -6], [1, 0]], b = [1, 0], c = [3, 3], d = 0.
        let mut a = mat![[-5.0, -6.0], [1.0, 0.0]];
        let mut b = [1.0, 0.0];
        let g = tb04bx(a.as_mut(), &mut b, &[3.0, 3.0], 0.0, &[-2.0, -3.0], &[0.0, 0.0], &[-1.0], &[0.0]).unwrap();
        assert!((g - 3.0).abs() < 1e-12, "{g}");
        // Complex pair poles -1 +- 2j: G(s) = 2 / (s^2 + 2 s + 5).
        let mut a = mat![[-2.0, -5.0], [1.0, 0.0]];
        let mut b = [1.0, 0.0];
        let g = tb04bx(a.as_mut(), &mut b, &[0.0, 2.0], 0.0, &[-1.0, -1.0], &[2.0, -2.0], &[], &[]).unwrap();
        assert!((g - 2.0).abs() < 1e-12, "{g}");
    }

    #[test]
    fn no_poles_gives_zero() {
        let mut a = faer::Mat::<f64>::zeros(0, 0);
        assert_eq!(tb04bx(a.as_mut(), &mut [], &[], 5.0, &[], &[], &[], &[]).unwrap(), 0.0);
    }
}
