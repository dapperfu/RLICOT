//! DLARF: apply an elementary reflector to a matrix (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use crate::la::simd;
use faer::{ColRef, MatMut};

/// DLARF: `C <- H * C` (`Side::Left`) or `C <- C * H` (`Side::Right`) with
/// `H = I - tau * v * v^T`. `v` holds the full vector (its first entry is
/// used as stored). `Side::Both` is treated as `Side::Left`.
/// Purpose: Apply Householder reflectors produced by DLARFG.
/// Rationale: Both sides work on contiguous columns: Left takes a dot per
/// column then an axpy; Right forms `w = C v` by column axpys, then
/// `C -= (tau w) v^T` by column axpys, avoiding row-strided access.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Reference: plans/20261219_184953_simd-vectorization.md
/// Reference: plans/20261220_092515_simd-slowdown-fixes.md
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    let vs = simd::col_slice(v);
    match side {
        Side::Right => {
            assert_eq!(vs.len(), n);
            simd::with_scratch(m, |w| {
                for (j, &vj) in vs.iter().enumerate() {
                    simd::axpy_from_col(vj, c.as_ref().col(j), w);
                }
                simd::scal(tau, w);
                for (j, &vj) in vs.iter().enumerate() {
                    simd::axpy_to_col(-vj, w, c.as_mut().col_mut(j));
                }
            });
        }
        _ => {
            assert_eq!(vs.len(), m);
            for j in 0..n {
                let w = tau * simd::dot_col_slice(c.as_ref().col(j), &vs);
                simd::axpy_to_col(-w, &vs, c.as_mut().col_mut(j));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn left_and_right() {
        let v = col![1.0, 2.0];
        let tau = 0.4;
        let h: Mat<f64> = Mat::<f64>::identity(2, 2) - Mat::<f64>::from_fn(2, 2, |i, j| tau * v[i] * v[j]);
        let c0 = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut c = c0.clone();
        dlarf(Side::Left, v.as_ref(), tau, c.as_mut());
        assert!((&c - &h * &c0).norm_max() < 1e-14);
        let mut c = c0.clone();
        dlarf(Side::Right, v.as_ref(), tau, c.as_mut());
        assert!((&c - &c0 * &h).norm_max() < 1e-14);
    }
}
