//! MB04NY: apply a reflector `H = I - tau u u'`, `u = [1; v]`, from the right to `[a B]` (SSS-MB04NY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::simd;
use faer::{ColMut, ColRef, MatMut};

/// MB04NY: `[a B] := [a B] * H` with `H = I - tau u u'`, `u = [1; v]`.
///
/// `a` is the single column of length `m`, `b` is `m x n`, `v` has length `n`
/// (logical order; a Fortran caller with `INCV < 0` passes the reversed storage).
/// `tau == 0` leaves `a` and `b` unchanged.
pub fn mb04ny(v: ColRef<'_, f64>, tau: f64, mut a: ColMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (a.nrows(), v.nrows());
    if b.nrows() != m {
        return Err(Error::IllegalArgument("B"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("V"));
    }
    if tau == 0.0 {
        return Ok(());
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    // Loop interchange: lanes run over the rows j; per-row sum order is unchanged.
    let vs = simd::col_slice(v);
    simd::with_col_mut(a.as_mut(), |av| {
        let mut sum = av.to_vec();
        for k in 0..n {
            simd::axpy(vs[k], &simd::mat_col(b.as_ref(), k), &mut sum);
        }
        for (x, s) in av.iter_mut().zip(&mut sum) {
            *s *= tau;
            *x -= *s;
        }
        for k in 0..n {
            simd::with_mat_col(b.as_mut(), k, |bk| simd::axpy(-vs[k], &sum, bk));
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Col, Mat};

    fn check(m: usize, n: usize) {
        let v = Col::from_fn(n, |i| 0.3 * i as f64 - 1.0);
        let tau = 0.7;
        let c0 = Mat::from_fn(m, n + 1, |i, j| (i * 7 + j * 3) as f64 % 5.0 - 2.0);
        let u = Col::from_fn(n + 1, |i| if i == 0 { 1.0 } else { v[i - 1] });
        let h: Mat<f64> = Mat::<f64>::identity(n + 1, n + 1) - (&u * u.transpose()) * faer::Scale(tau);
        let exp: Mat<f64> = &c0 * &h;
        let mut a = c0.col(0).to_owned();
        let mut b = c0.subcols(1, n).to_owned();
        mb04ny(v.as_ref(), tau, a.as_mut(), b.as_mut()).unwrap();
        for i in 0..m {
            assert!((a[i] - exp[(i, 0)]).abs() < 1e-13);
            for j in 0..n {
                assert!((b[(i, j)] - exp[(i, j + 1)]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn matches_dense_product() {
        for n in [0, 1, 3, 9, 10, 14] {
            check(4, n);
        }
        check(0, 3);
    }

    #[test]
    fn tau_zero_and_errors() {
        let mut a = Col::from_fn(2, |i| i as f64);
        let mut b = Mat::<f64>::zeros(2, 1);
        mb04ny(Col::<f64>::zeros(1).as_ref(), 0.0, a.as_mut(), b.as_mut()).unwrap();
        assert_eq!(a[1], 1.0);
        assert!(mb04ny(Col::<f64>::zeros(2).as_ref(), 1.0, a.as_mut(), b.as_mut()).is_err());
    }
}
