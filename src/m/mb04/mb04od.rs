//! MB04OD: QR factorization of `[R; A]` with `R` upper triangular, applied to `[B; C]` (SSS-MB04OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use crate::m::mb04::mb04oy;
use crate::types::Uplo;
use faer::{Col, MatMut};

/// MB04OD: `Q' [R B; A C] = [R_ B_; 0 C_]` with Householder reflectors.
///
/// `r` is `n x n` upper triangular (strict lower part not referenced), `a` is `p x n`
/// (`Uplo::Upper`: upper trapezoidal, only `A(1:min(i,p), i)` is used, the rest is
/// not referenced), `b` is `n x m`, `c` is `p x m`. On exit `r` holds `R_`, `a`
/// the reflector vectors, `b` and `c` the transformed blocks. Returns `TAU` (length `n`).
/// Purpose: Structured QR update used by square-root filters and least-squares updates.
/// Reference: Req: SSS-MB04OD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04od(
    uplo: Uplo,
    mut r: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Vec<f64>> {
    let n = r.nrows();
    let p = a.nrows();
    let m = b.ncols();
    if r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != p || c.ncols() != m {
        return Err(Error::IllegalArgument("C"));
    }
    let mut tau = vec![0.0; n];
    if n.min(p) == 0 {
        return Ok(tau);
    }
    for i in 0..n {
        let im = match uplo {
            Uplo::Upper => (i + 1).min(p),
            Uplo::Lower => p,
        };
        let mut alpha = r[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(0, im));
        r[(i, i)] = alpha;
        let v: Col<f64> = a.as_ref().col(i).subrows(0, im).to_owned();
        if i + 1 < n {
            mb04oy(
                v.as_ref(),
                tau[i],
                r.as_mut().row_mut(i).subcols_mut(i + 1, n - i - 1),
                a.as_mut().submatrix_mut(0, i + 1, im, n - i - 1),
            )?;
        }
        if m > 0 {
            mb04oy(v.as_ref(), tau[i], b.as_mut().row_mut(i), c.as_mut().subrows_mut(0, im))?;
        }
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn check(uplo: Uplo, n: usize, m: usize, p: usize) {
        let r0 = Mat::from_fn(n, n, |i, j| if i <= j { 1.0 + ((i * 3 + j * 5) % 7) as f64 } else { 0.0 });
        let a0 = Mat::from_fn(p, n, |i, j| {
            if uplo == Uplo::Upper && i > j {
                0.0
            } else {
                ((i * 2 + j * 7) % 5) as f64 - 1.5
            }
        });
        let b0 = Mat::from_fn(n, m, |i, j| ((i + 2 * j) % 3) as f64 + 0.5);
        let c0 = Mat::from_fn(p, m, |i, j| ((3 * i + j) % 4) as f64 - 1.0);
        let (mut r, mut a, mut b, mut c) = (r0.clone(), a0.clone(), b0.clone(), c0.clone());
        mb04od(uplo, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        // Orthogonal invariants: R'R + A'A = R_'R_, R'B + A'C = R_'B_, B'B + C'C = B_'B_ + C_'C_.
        let ru = Mat::from_fn(n, n, |i, j| if i <= j { r[(i, j)] } else { 0.0 });
        let lhs: Mat<f64> = r0.transpose() * &r0 + a0.transpose() * &a0;
        let rhs: Mat<f64> = ru.transpose() * &ru;
        assert!((&lhs - &rhs).norm_max() < 1e-12);
        let lb: Mat<f64> = r0.transpose() * &b0 + a0.transpose() * &c0;
        let rb: Mat<f64> = ru.transpose() * &b;
        assert!((&lb - &rb).norm_max() < 1e-12);
        let tb: Mat<f64> = b0.transpose() * &b0 + c0.transpose() * &c0;
        let tb2: Mat<f64> = b.transpose() * &b + c.transpose() * &c;
        assert!((&tb - &tb2).norm_max() < 1e-12);
    }

    #[test]
    fn orthogonal_invariants() {
        for &(n, m, p) in &[(3, 2, 2), (4, 0, 6), (5, 3, 1), (1, 1, 1), (0, 2, 2), (3, 2, 0)] {
            check(Uplo::Lower, n, m, p);
            check(Uplo::Upper, n, m, p);
        }
    }

    #[test]
    fn dimension_errors() {
        let mut r = mat![[1.0]];
        let mut a = Mat::<f64>::zeros(1, 2);
        let mut b = Mat::<f64>::zeros(1, 1);
        let mut c = Mat::<f64>::zeros(1, 1);
        assert!(mb04od(Uplo::Lower, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).is_err());
    }
}
