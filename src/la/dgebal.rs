//! DGEBAL with JOB = 'S' (LAPACK 3.0 form): diagonal scaling that balances row and column norms.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::idamax::idamax;
use crate::error::{Error, Result};
use faer::MatMut;

/// DGEBAL (JOB = 'S', so ILO = 1, IHI = N): `a := D^-1 a D`; returns diag(D).
/// Follows reference LAPACK 3.0 (off-diagonal 1-norms, scaling by powers of 8),
/// the version that produced the SLICOT example results; LAPACK 3.5+ uses
/// 2-norms and powers of 2, so balanced matrices differ by powers of 2.
/// Fails with IllegalArgument("A") when a NaN is met.
pub fn dgebal_scale(mut a: MatMut<'_, f64>) -> Result<Vec<f64>> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    let mut scale = vec![1.0; n];
    const SCLFAC: f64 = 8.0;
    const FACTOR: f64 = 0.95;
    let sfmin1 = SAFE_MIN / PRECISION;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    let mut noconv = true;
    while noconv {
        noconv = false;
        for i in 0..n {
            let mut c: f64 = (0..n).filter(|&j| j != i).map(|j| a[(j, i)].abs()).sum();
            let mut r: f64 = (0..n).filter(|&j| j != i).map(|j| a[(i, j)].abs()).sum();
            let ica = idamax(a.as_ref().col(i));
            let mut ca = a[(ica, i)].abs();
            let ira = idamax(a.as_ref().row(i).transpose());
            let mut ra = a[(i, ira)].abs();
            if c == 0.0 || r == 0.0 {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return Err(Error::IllegalArgument("A"));
            }
            let mut g = r / SCLFAC;
            let mut f = 1.0f64;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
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
    Ok(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn balances() {
        let a0 = mat![[1.0, 1000.0], [0.001, 1.0]];
        let mut a = a0.clone();
        let d = dgebal_scale(a.as_mut()).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(a[(i, j)], a0[(i, j)] * d[j] / d[i]);
            }
        }
        assert!(a[(0, 1)].abs() < 100.0);
    }
}
