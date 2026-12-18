//! DORMRZ: multiply by the orthogonal matrix Z of DTZRZF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarz::dlarz;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// Purpose: DORMRZ: `c = op(Z) c` (`Side::Left`) or `c = c op(Z)` (`Side::Right`),
/// with `Z = H(0) ... H(k-1)` stored by DTZRZF in rows 0..k of `a` (reflector
/// i uses `a[(i, nq-l..nq)]`, l = `a.ncols() - k`) and `tau`.
/// Rationale: Unblocked DORMR3 order; the blocked LAPACK code gives the same product.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dormrz(side: Side, trans: Trans, a: MatRef<'_, f64>, tau: &[f64], mut c: MatMut<'_, f64>) {
    let k = a.nrows();
    let nq = if side == Side::Left { c.nrows() } else { c.ncols() };
    assert_eq!(a.ncols(), nq);
    let l = nq - k;
    let forward = (side == Side::Left) != (trans == Trans::No);
    let order: Vec<usize> = if forward { (0..k).collect() } else { (0..k).rev().collect() };
    for i in order {
        let v = Col::from_fn(l, |j| a[(i, nq - l + j)]);
        let sub = if side == Side::Left {
            c.as_mut().subrows_mut(i, nq - i)
        } else {
            c.as_mut().subcols_mut(i, nq - i)
        };
        dlarz(side, v.as_ref(), tau[i], sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dtzrzf::dtzrzf;
    use faer::{mat, Mat};

    #[test]
    fn z_is_orthogonal_and_factors_a() {
        let a0 = mat![[2.0, 1.0, 3.0, -1.0], [0.0, 4.0, 1.0, 2.0]];
        let mut a = a0.clone();
        let tau = dtzrzf(a.as_mut());
        let mut z = Mat::<f64>::identity(4, 4);
        dormrz(Side::Left, Trans::No, a.as_ref(), &tau, z.as_mut());
        let mut zt = Mat::<f64>::identity(4, 4);
        dormrz(Side::Right, Trans::Yes, a.as_ref(), &tau, zt.as_mut());
        assert!((&z - zt.transpose()).norm_max() < 1e-14);
        let mut r0 = Mat::<f64>::zeros(2, 4);
        for j in 0..2 {
            for i in 0..=j {
                r0[(i, j)] = a[(i, j)];
            }
        }
        let back: Mat<f64> = &r0 * &z;
        assert!((&back - &a0).norm_max() < 1e-14);
        let id: Mat<f64> = &z * z.transpose();
        assert!((&id - Mat::<f64>::identity(4, 4)).norm_max() < 1e-14);
    }
}
