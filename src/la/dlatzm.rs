//! DLATZM: apply `H = I - tau * [1; v] * [1; v]'` to a matrix split into
//! two parts that need not be adjacent. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use crate::la::simd;
use faer::{ColRef, MatMut};

/// DLATZM: `[c1; c2] = H * [c1; c2]` (`Side::Left`, `c1` is 1-by-n) or
/// `[c1 c2] = [c1 c2] * H` (`Side::Right`, `c1` is m-by-1); `v` has the
/// length of `c2`'s rows (Left) or columns (Right). Does nothing when `tau = 0`.
/// Both sides run on contiguous columns of `c2`: Left takes a dot per
/// column, Right forms `w` by column axpys.
/// Reference: plans/20261219_184953_simd-vectorization.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dlatzm(side: Side, v: ColRef<'_, f64>, tau: f64, mut c1: MatMut<'_, f64>, mut c2: MatMut<'_, f64>) {
    assert!(side != Side::Both);
    if tau == 0.0 {
        return;
    }
    let vs = simd::col_slice(v);
    if side == Side::Left {
        let n = c1.ncols();
        assert!(c1.nrows() == 1 && c2.ncols() == n && c2.nrows() == vs.len());
        for j in 0..n {
            let tw = tau * (c1[(0, j)] + simd::dot_col_slice(c2.as_ref().col(j), &vs));
            simd::axpy_to_col(-tw, &vs, c2.as_mut().col_mut(j));
            c1[(0, j)] -= tw;
        }
    } else {
        let m = c1.nrows();
        assert!(c1.ncols() == 1 && c2.nrows() == m && c2.ncols() == vs.len());
        // w = tau * (c1 + c2 * v)
        simd::with_scratch(m, |w| {
            for (i, wi) in w.iter_mut().enumerate() {
                *wi = c1[(i, 0)];
            }
            for (j, &vj) in vs.iter().enumerate() {
                simd::axpy_from_col(vj, c2.as_ref().col(j), w);
            }
            simd::scal(tau, w);
            simd::axpy_to_col(-1.0, w, c1.as_mut().col_mut(0));
            for (j, &vj) in vs.iter().enumerate() {
                simd::axpy_to_col(-vj, w, c2.as_mut().col_mut(j));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn matches_dense_reflector() {
        let v = col![0.5, -2.0];
        let tau = 0.7;
        let u = col![1.0, 0.5, -2.0];
        let h = Mat::<f64>::identity(3, 3) - &u * u.transpose() * tau;
        let c = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let exp: Mat<f64> = &h * &c;
        let mut x = c.clone();
        let (c1, c2) = x.as_mut().split_at_row_mut(1);
        dlatzm(Side::Left, v.as_ref(), tau, c1, c2);
        assert!((&x - &exp).norm_max() < 1e-14);
        let ct = c.transpose().to_owned();
        let exp: Mat<f64> = &ct * &h;
        let mut y = ct.clone();
        let (c1, c2) = y.as_mut().split_at_col_mut(1);
        dlatzm(Side::Right, v.as_ref(), tau, c1, c2);
        assert!((&y - &exp).norm_max() < 1e-14);
    }
}
