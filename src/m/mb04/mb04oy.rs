//! MB04OY: apply a reflector `H = I - tau u u'`, `u = [1; v]`, from the left to `[a; B]` (SSS-MB04OY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::simd;
use faer::{ColRef, MatMut, RowMut};

/// MB04OY: `[a; B] := H * [a; B]` with `H = I - tau u u'`, `u = [1; v]`.
///
/// `a` is the single row of length `n`, `b` is `m x n`, `v` has length `m`.
/// `tau == 0` leaves `a` and `b` unchanged.
pub fn mb04oy(v: ColRef<'_, f64>, tau: f64, mut a: RowMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (v.nrows(), a.ncols());
    if b.nrows() != m {
        return Err(Error::IllegalArgument("V"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if tau == 0.0 {
        return Ok(());
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    let vs = simd::col_slice(v);
    for j in 0..n {
        let sum = a[j] + simd::dot(&vs, &simd::mat_col(b.as_ref(), j));
        a[j] -= sum * tau;
        simd::with_mat_col(b.as_mut(), j, |bj| simd::axpy(-(sum * tau), &vs, bj));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Col, Mat};

    fn check(m: usize, n: usize) {
        let v = Col::from_fn(m, |i| 0.3 * i as f64 - 1.0);
        let tau = 0.7;
        let c0 = Mat::from_fn(m + 1, n, |i, j| (i * 7 + j * 3) as f64 % 5.0 - 2.0);
        let u = Col::from_fn(m + 1, |i| if i == 0 { 1.0 } else { v[i - 1] });
        let h: Mat<f64> = Mat::<f64>::identity(m + 1, m + 1) - (&u * u.transpose()) * faer::Scale(tau);
        let exp: Mat<f64> = &h * &c0;
        let mut a = c0.row(0).to_owned();
        let mut b = c0.subrows(1, m).to_owned();
        mb04oy(v.as_ref(), tau, a.as_mut(), b.as_mut()).unwrap();
        for j in 0..n {
            assert!((a[j] - exp[(0, j)]).abs() < 1e-13);
            for i in 0..m {
                assert!((b[(i, j)] - exp[(i + 1, j)]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn matches_dense_product() {
        for m in [0, 1, 3, 9, 10, 14] {
            check(m, 4);
        }
        check(3, 0);
    }

    #[test]
    fn errors() {
        let mut a = faer::Row::<f64>::zeros(2);
        let mut b = Mat::<f64>::zeros(1, 2);
        assert!(mb04oy(Col::<f64>::zeros(2).as_ref(), 1.0, a.as_mut(), b.as_mut()).is_err());
    }
}
