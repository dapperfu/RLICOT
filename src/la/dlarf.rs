//! DLARF/DLARFX: apply an elementary reflector to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// Purpose: apply `H = I - tau v v^T` from the left (`H C`) or right (`C H`).
/// Rationale: DLARFX differs from DLARF only by unrolling, so one routine serves both.
/// Assumptions: `v` holds the full vector including its unit entry; `Side::Both` acts as `Right`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarf(side: Side, v: ColRef<'_, f64>, tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    if side == Side::Left {
        assert_eq!(v.nrows(), c.nrows());
        for j in 0..c.ncols() {
            let mut w = 0.0;
            for i in 0..c.nrows() {
                w += v[i] * c[(i, j)];
            }
            w *= tau;
            for i in 0..c.nrows() {
                c[(i, j)] -= w * v[i];
            }
        }
    } else {
        assert_eq!(v.nrows(), c.ncols());
        for i in 0..c.nrows() {
            let mut w = 0.0;
            for j in 0..c.ncols() {
                w += c[(i, j)] * v[j];
            }
            w *= tau;
            for j in 0..c.ncols() {
                c[(i, j)] -= w * v[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn left_right() {
        let v = col![1.0, 1.0];
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarf(Side::Left, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[-3.0, -4.0], [-1.0, -2.0]]);
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarf(Side::Right, v.as_ref(), 1.0, c.as_mut());
        assert_eq!(c, mat![[-2.0, -1.0], [-4.0, -3.0]]);
    }
}
