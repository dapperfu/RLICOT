//! MB04MD: balance a general real matrix to reduce its 1-norm (SSS-MB04MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dlange::{dlange, Norm};
use crate::la::idamax::idamax;
use faer::MatMut;

/// MB04MD: `a := D^-1 a D` with diagonal D chosen to reduce the 1-norm.
/// `maxred` (> 1, or <= 0 for the default 10) bounds the norm reduction when
/// zero rows or columns occur; it must not lie in (0, 1).
/// Returns `(scale, ratio)`: diag(D) and `||A||_1 / ||D^-1 A D||_1`
/// (`ratio = maxred` unchanged when `a` is zero or empty).
/// Purpose: reduce the norm of a matrix before eigenvalue computation.
/// Reference: Req: SSS-MB04MD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04md(maxred: f64, mut a: MatMut<'_, f64>) -> Result<(Vec<f64>, f64)> {
    let n = a.nrows();
    if maxred > 0.0 && maxred < 1.0 {
        return Err(Error::IllegalArgument("MAXRED"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let mut scale = vec![1.0; n];
    if n == 0 {
        return Ok((scale, maxred));
    }
    let anorm = dlange(Norm::One, a.as_ref());
    if anorm == 0.0 {
        return Ok((scale, maxred));
    }
    const SCLFAC: f64 = 10.0;
    const FACTOR: f64 = 0.95;
    let sfmin1 = SAFE_MIN / PRECISION;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    let sred = if maxred <= 0.0 { 10.0 } else { maxred };
    let maxnrm = (anorm / sred).max(sfmin1);
    let mut noconv = true;
    while noconv {
        noconv = false;
        for i in 0..n {
            let mut c = 0.0f64;
            let mut r = 0.0f64;
            for j in 0..n {
                if j != i {
                    c += a[(j, i)].abs();
                    r += a[(i, j)].abs();
                }
            }
            let mut ca = a[(idamax(a.as_ref().col(i)), i)].abs();
            let mut ra = a[(i, idamax(a.as_ref().row(i).transpose()))].abs();
            if c == 0.0 && r == 0.0 {
                continue;
            }
            if c == 0.0 {
                if r <= maxnrm {
                    continue;
                }
                c = maxnrm;
            }
            if r == 0.0 {
                if c <= maxnrm {
                    continue;
                }
                r = maxnrm;
            }
            let mut g = r / SCLFAC;
            let mut f = 1.0f64;
            let s = c + r;
            while !(c >= g || f.max(c).max(ca) >= sfmax2 || r.min(g).min(ra) <= sfmin2) {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while !(g < r || r.max(ra) >= sfmax2 || f.min(c).min(g).min(ca) <= sfmin2) {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }
            if c + r >= FACTOR * s {
                continue;
            }
            if f < 1.0 && scale[i] < 1.0 && f * scale[i] <= sfmin1 {
                continue;
            }
            if f > 1.0 && scale[i] > 1.0 && scale[i] >= sfmax1 / f {
                continue;
            }
            let g = 1.0 / f;
            scale[i] *= f;
            noconv = true;
            for j in 0..n {
                a[(i, j)] *= g;
            }
            for j in 0..n {
                a[(j, i)] *= f;
            }
        }
    }
    let ratio = anorm / dlange(Norm::One, a.as_ref());
    Ok((scale, ratio))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reduces_norm() {
        let mut a = mat![[1.0, 100.0], [0.01, 1.0]];
        let (s, red) = mb04md(0.0, a.as_mut()).unwrap();
        assert!(red > 1.0);
        assert_eq!(s, vec![100.0, 1.0]);
        assert_eq!(a, mat![[1.0, 1.0], [1.0, 1.0]]);
        assert!(mb04md(0.5, a.as_mut()).is_err());
    }
}
