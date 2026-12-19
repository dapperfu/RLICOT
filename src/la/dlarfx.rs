//! DLARFX: apply an elementary reflector H = I - tau v v' with a fully
//! stored vector v (LAPACK). Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::MatMut;

/// Purpose: reflectors whose vector does not have an implicit leading 1.
/// Reference: plans/20261218_173616_complete-slicot-port.md
///
/// DLARFX: overwrite `c` (m x n) with `H c` (`Side::Left`, `v` of length m)
/// or `c H` (`Side::Right`, `v` of length n). `tau = 0` leaves `c` unchanged.
/// The sums are taken in the same order as the LAPACK unrolled code.
pub fn dlarfx(side: Side, v: &[f64], tau: f64, mut c: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let (m, n) = (c.nrows(), c.ncols());
    if matches!(side, Side::Left) {
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..m {
                sum += v[i] * c[(i, j)];
            }
            for i in 0..m {
                c[(i, j)] -= sum * (tau * v[i]);
            }
        }
    } else {
        for i in 0..m {
            let mut sum = 0.0;
            for j in 0..n {
                sum += v[j] * c[(i, j)];
            }
            for j in 0..n {
                c[(i, j)] -= sum * (tau * v[j]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn left_and_right_reflect() {
        // v = [1; 1] / unit, tau = 1 gives H = [0 -1; -1 0].
        let v = [1.0, 1.0];
        let mut c = mat![[1.0, 2.0], [3.0, 4.0]];
        dlarfx(Side::Left, &v, 1.0, c.as_mut());
        assert_eq!(c, mat![[-3.0, -4.0], [-1.0, -2.0]]);
        dlarfx(Side::Right, &v, 1.0, c.as_mut());
        assert_eq!(c, mat![[4.0, 3.0], [2.0, 1.0]]);
        dlarfx(Side::Right, &v, 0.0, c.as_mut());
        assert_eq!(c, mat![[4.0, 3.0], [2.0, 1.0]]);
    }
}
