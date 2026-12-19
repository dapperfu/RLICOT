//! MB04ND: RQ factorization of `[A R]` with `R` upper triangular, applied to `[C B]` (SSS-MB04ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use crate::m::mb04::mb04ny;
use crate::types::Uplo;
use faer::{Col, MatMut};

fn reflect(i: usize, ip: usize, im: usize, r: &mut MatMut<'_, f64>, a: &mut MatMut<'_, f64>) -> f64 {
    let mut alpha = r[(i, i)];
    let t = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(ip, im).transpose_mut());
    r[(i, i)] = alpha;
    t
}

/// MB04ND: `[A R; C B] Q = [0 R_; C_ B_]` with Householder reflectors.
///
/// `r` is `n x n` upper triangular (strict lower part not referenced), `a` is `n x p`
/// (`Uplo::Upper`: upper trapezoidal, only the last `min(n-i+1, p)` entries of row `i`
/// are used), `b` is `m x n`, `c` is `m x p`. On exit `r` holds `R_`, `a` the reflector
/// vectors (row `i` of `a`), `b` and `c` the transformed blocks. Returns `TAU` (length `n`).
/// Purpose: Structured RQ update used by square-root filters.
/// Reference: Req: SSS-MB04ND, plans/20261218_173616_complete-slicot-port.md
pub fn mb04nd(
    uplo: Uplo,
    mut r: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Vec<f64>> {
    let n = r.nrows();
    let p = a.ncols();
    let m = b.nrows();
    if r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if a.nrows() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != m || c.ncols() != p {
        return Err(Error::IllegalArgument("C"));
    }
    let mut tau = vec![0.0; n];
    if n.min(p) == 0 {
        return Ok(tau);
    }
    match uplo {
        Uplo::Upper => {
            for i in (0..n).rev() {
                let im = (n - i).min(p);
                let ip = if p + i + 1 > n { p + i - n } else { 0 };
                tau[i] = reflect(i, ip, im, &mut r, &mut a);
                let v: Col<f64> = a.as_ref().row(i).subcols(ip, im).transpose().to_owned();
                if i > 0 {
                    mb04ny(
                        v.as_ref(),
                        tau[i],
                        r.as_mut().col_mut(i).subrows_mut(0, i),
                        a.as_mut().submatrix_mut(0, ip, i, im),
                    )?;
                }
                if m > 0 {
                    mb04ny(v.as_ref(), tau[i], b.as_mut().col_mut(i), c.as_mut().subcols_mut(ip, im))?;
                }
            }
        }
        Uplo::Lower => {
            for i in (1..n).rev() {
                tau[i] = reflect(i, 0, p, &mut r, &mut a);
                let v: Col<f64> = a.as_ref().row(i).transpose().to_owned();
                mb04ny(v.as_ref(), tau[i], r.as_mut().col_mut(i).subrows_mut(0, i), a.as_mut().subrows_mut(0, i))?;
            }
            tau[0] = reflect(0, 0, p, &mut r, &mut a);
            if m > 0 {
                for i in (0..n).rev() {
                    let v: Col<f64> = a.as_ref().row(i).transpose().to_owned();
                    mb04ny(v.as_ref(), tau[i], b.as_mut().col_mut(i), c.as_mut())?;
                }
            }
        }
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn check(uplo: Uplo, n: usize, m: usize, p: usize) {
        let f = |i: usize, j: usize, s: f64| ((i * 7 + j * 3) as f64 * s).sin() + if i == j { 2.0 } else { 0.0 };
        let r0 = Mat::from_fn(n, n, |i, j| if i <= j { f(i, j, 0.37) } else { 0.0 });
        let a0 = Mat::from_fn(n, p, |i, j| {
            let keep = match uplo {
                Uplo::Upper => j + n >= p + i,
                Uplo::Lower => true,
            };
            if keep { f(i, j, 0.91) } else { 0.0 }
        });
        let b0 = Mat::from_fn(m, n, |i, j| f(i, j, 1.3));
        let c0 = Mat::from_fn(m, p, |i, j| f(i, j, 0.53));
        let (mut r, mut a, mut b, mut c) = (r0.clone(), a0.clone(), b0.clone(), c0.clone());
        mb04nd(uplo, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        for i in 0..n {
            for j in 0..i {
                r[(i, j)] = 0.0;
            }
        }
        // Row products are invariant under the orthogonal Q.
        let l0: Mat<f64> = &a0 * a0.transpose() + &r0 * r0.transpose();
        let l1: Mat<f64> = &r * r.transpose();
        assert!((&l0 - &l1).norm_max() < 1e-12);
        let x0: Mat<f64> = &c0 * a0.transpose() + &b0 * r0.transpose();
        let x1: Mat<f64> = &b * r.transpose();
        assert!((&x0 - &x1).norm_max() < 1e-12);
        let y0: Mat<f64> = &c0 * c0.transpose() + &b0 * b0.transpose();
        let y1: Mat<f64> = &c * c.transpose() + &b * b.transpose();
        assert!((&y0 - &y1).norm_max() < 1e-12);
    }

    #[test]
    fn orthogonal_invariants() {
        for &(n, m, p) in &[(3, 2, 2), (4, 0, 6), (5, 3, 1), (1, 1, 1), (0, 2, 2), (3, 2, 0), (2, 2, 5)] {
            check(Uplo::Lower, n, m, p);
            check(Uplo::Upper, n, m, p);
        }
    }

    #[test]
    fn dimension_errors() {
        let mut r = mat![[1.0]];
        let mut a = Mat::<f64>::zeros(2, 1);
        let mut b = Mat::<f64>::zeros(1, 1);
        let mut c = Mat::<f64>::zeros(1, 1);
        assert!(mb04nd(Uplo::Lower, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).is_err());
    }
}
