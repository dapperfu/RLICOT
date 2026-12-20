//! DLARZ: apply an RZ elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use crate::la::simd;
use faer::{ColRef, MatMut};

/// Purpose: DLARZ: `c = H c` (`Side::Left`) or `c = c H` (`Side::Right`) with
/// `H = I - tau u u'`, `u = [1; 0 ... 0; v]` and `v` of length l placed in the
/// last l rows (left) or columns (right) of `c`.
/// Rationale: The zero block of u is skipped, as in LAPACK.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Both sides run on contiguous columns of `c`: Left takes a dot per column,
/// Right forms `w` by column axpys.
/// Reference: plans/20261219_184953_simd-vectorization.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dlarz(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    assert!(side != Side::Both, "dlarz: Side::Both is not a valid side");
    if tau == 0.0 {
        return;
    }
    let vs = simd::col_slice(v);
    let l = vs.len();
    if side == Side::Left {
        let off = c.nrows() - l;
        for j in 0..c.ncols() {
            let tw = tau * (c[(0, j)] + simd::dot_col_slice(c.as_ref().col(j).subrows(off, l), &vs));
            c[(0, j)] -= tw;
            simd::axpy_to_col(-tw, &vs, c.as_mut().col_mut(j).subrows_mut(off, l));
        }
    } else {
        let off = c.ncols() - l;
        simd::with_scratch(c.nrows(), |w| {
            for (i, wi) in w.iter_mut().enumerate() {
                *wi = c[(i, 0)];
            }
            for (k, &vk) in vs.iter().enumerate() {
                simd::axpy_from_col(vk, c.as_ref().col(off + k), w);
            }
            simd::scal(tau, w);
            simd::axpy_to_col(-1.0, w, c.as_mut().col_mut(0));
            for (k, &vk) in vs.iter().enumerate() {
                simd::axpy_to_col(-vk, w, c.as_mut().col_mut(off + k));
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
        let v = col![0.5];
        let tau = 1.6;
        let u = [1.0, 0.0, 0.5];
        let h = Mat::from_fn(3, 3, |i, j| (if i == j { 1.0 } else { 0.0 }) - tau * u[i] * u[j]);
        let c0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut c = c0.clone();
        dlarz(Side::Left, v.as_ref(), tau, c.as_mut());
        assert!((&c - &h * &c0).norm_max() < 1e-14);
        let mut c = c0.clone();
        dlarz(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-14);
    }
}
