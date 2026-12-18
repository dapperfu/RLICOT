//! TB01VY: state-space system from its output normal form parameters (SSS-TB01VY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatMut};

/// Whether TB01VY maps the A/C parameters bijectively (Fortran APPLY = 'A' or 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Apply {
    Bijective,
    None,
}

/// TB01VY: build `(A, B, C, D)` and `x0` of the discrete-time system whose
/// output normal form parameter vector is `theta`
/// (length at least `n*(l+m+1)+l*m`). The sizes come from `a` (`n x n`),
/// `b` (`n x m`), `c` (`l x n`), `d` (`l x m`) and `x0` (length `n`).
///
/// Purpose: Port of SLICOT TB01VY.
/// Rationale: The N orthogonal transformations are applied in the Fortran order, so results agree to rounding.
/// Reference: Req: SSS-TB01VY, plans/20261218_173616_complete-slicot-port.md
pub fn tb01vy(
    apply: Apply,
    theta: &[f64],
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    x0: &mut [f64],
) -> Result<()> {
    let n = a.nrows();
    let m = b.ncols();
    let l = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if m > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if n > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != l || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if x0.len() < n {
        return Err(Error::IllegalArgument("X0"));
    }
    if theta.len() < n * (l + m + 1) + l * m {
        return Err(Error::IllegalArgument("LTHETA"));
    }
    if n.max(m).max(l) == 0 {
        return Ok(());
    }
    for j in 0..m {
        for i in 0..n {
            b[(i, j)] = theta[n * l + j * n + i];
        }
        for i in 0..l {
            d[(i, j)] = theta[n * (l + m) + j * l + i];
        }
    }
    if n == 0 {
        return Ok(());
    }
    if l == 0 {
        x0[..n].copy_from_slice(&theta[n * m..n * m + n]);
        return Ok(());
    }
    let tobypi = 0.5 / 1.0f64.atan();
    let mut w = Mat::<f64>::from_fn(n + l, n, |i, j| if i == l + j { 1.0 } else { 0.0 });
    let mut cv = vec![0.0; l];
    let mut wk = vec![0.0; n];
    for i in (1..=n).rev() {
        let r0 = n - i;
        cv.copy_from_slice(&theta[(i - 1) * l..i * l]);
        let mut ti = cv.iter().map(|x| x * x).sum::<f64>().sqrt();
        if apply == Apply::Bijective && ti != 0.0 {
            let factor = tobypi * ti.atan() / ti;
            cv.iter_mut().for_each(|x| *x *= factor);
            ti *= factor;
        }
        let ri = ((1.0 - ti) * (1.0 + ti)).sqrt();
        for j in 0..n {
            wk[j] = -(0..l).map(|k| w[(r0 + k, j)] * cv[k]).sum::<f64>();
        }
        let alpha = if ti > 0.0 { (1.0 - ri) / ti / ti } else { 0.5 };
        for j in 0..n {
            let s = alpha * wk[j] + w[(r0 + l, j)];
            for k in 0..l {
                w[(r0 + k, j)] += cv[k] * s;
            }
            wk[j] += ri * w[(r0 + l, j)];
            for k in (r0 + 1..=r0 + l).rev() {
                w[(k, j)] = w[(k - 1, j)];
            }
            w[(r0, j)] = wk[j];
        }
    }
    for j in 0..n {
        for k in 0..l {
            c[(k, j)] = w[(k, j)];
        }
        for k in 0..n {
            a[(k, j)] = w[(l + k, j)];
        }
    }
    let off = n * (l + m) + l * m;
    x0[..n].copy_from_slice(&theta[off..off + n]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_normal_form_is_orthonormal() {
        // [A; C] has orthonormal columns in the output normal form.
        let (n, m, l) = (3, 1, 2);
        let theta: Vec<f64> = (0..n * (l + m + 1) + l * m).map(|k| 0.1 * k as f64 - 0.3).collect();
        let mut a = Mat::zeros(n, n);
        let mut b = Mat::zeros(n, m);
        let mut c = Mat::zeros(l, n);
        let mut d = Mat::zeros(l, m);
        let mut x0 = vec![0.0; n];
        tb01vy(Apply::Bijective, &theta, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), &mut x0).unwrap();
        let ac = Mat::from_fn(n + l, n, |i, j| if i < l { c[(i, j)] } else { a[(i - l, j)] });
        let g = ac.transpose() * &ac;
        for i in 0..n {
            for j in 0..n {
                let e = if i == j { 1.0 } else { 0.0 };
                assert!((g[(i, j)] - e).abs() < 1e-14);
            }
        }
        assert_eq!(b[(0, 0)], theta[n * l]);
        assert_eq!(d[(1, 0)], theta[n * (l + m) + 1]);
        assert_eq!(x0[2], theta[n * (l + m) + l * m + 2]);
    }

    #[test]
    fn short_theta() {
        let mut a = Mat::zeros(1, 1);
        let mut b = Mat::zeros(1, 0);
        let mut c = Mat::zeros(1, 1);
        let mut d = Mat::zeros(1, 0);
        let r = tb01vy(Apply::None, &[0.0], a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), &mut [0.0]);
        assert_eq!(r, Err(Error::IllegalArgument("LTHETA")));
    }
}
