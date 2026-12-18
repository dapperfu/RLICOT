//! MB04OX: QR factorization of `[U; x']` with `U` upper triangular, by Givens rotations (SSS-MB04OX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::drot::drot;
use faer::{ColMut, MatMut};

/// MB04OX: overwrite the `n x n` upper triangle of `a` with `R` such that
/// `R'R = U'U + x x'` (rank-one Cholesky update). The strictly lower part of `a`
/// is not referenced; `x` is destroyed.
pub fn mb04ox(mut a: MatMut<'_, f64>, mut x: ColMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if x.nrows() != n {
        return Err(Error::IllegalArgument("X"));
    }
    for i in 0..n {
        let (c, s, r) = dlartg(a[(i, i)], x[i]);
        a[(i, i)] = r;
        let row = a.as_mut().row_mut(i).subcols_mut(i + 1, n - i - 1).transpose_mut();
        drot(row, x.as_mut().subrows_mut(i + 1, n - i - 1), c, s);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Col, Mat};

    #[test]
    fn rank_one_update() {
        let n = 5;
        let u = Mat::from_fn(n, n, |i, j| if i <= j { 1.0 + ((i + 2 * j) % 4) as f64 } else { 0.0 });
        let x = Col::from_fn(n, |i| 0.5 * i as f64 - 1.0);
        let exp: Mat<f64> = u.transpose() * &u + &x * x.transpose();
        let mut a = u.clone();
        for i in 1..n {
            a[(i, 0)] = f64::NAN;
        }
        let mut xw = x.clone();
        mb04ox(a.as_mut(), xw.as_mut()).unwrap();
        for i in 1..n {
            assert!(a[(i, 0)].is_nan());
        }
        let r = Mat::from_fn(n, n, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let got: Mat<f64> = r.transpose() * &r;
        assert!((&got - &exp).norm_max() < 1e-12);
        mb04ox(Mat::<f64>::zeros(0, 0).as_mut(), Col::<f64>::zeros(0).as_mut()).unwrap();
        assert!(mb04ox(a.as_mut(), Col::<f64>::zeros(2).as_mut()).is_err());
    }
}
