//! DLATZM: apply a Householder reflector stored as [1; v] to a matrix split as [C1; C2].
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::{ColRef, MatMut};

/// DLATZM: apply `H = I - tau [1; v][1; v]'` from the left to `[c1; c2]`
/// (`c1` is `1 x n`, `c2` is `len(v) x n`) or from the right to `[c1, c2]`
/// (`c1` is `m x 1`, `c2` is `m x len(v)`). `Side::Both` is treated as `Left`.
///
/// Purpose: TB01MD/TB01ND apply reflectors whose leading row or column is not adjacent to the rest.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlatzm(side: Side, v: ColRef<'_, f64>, tau: f64, mut c1: MatMut<'_, f64>, mut c2: MatMut<'_, f64>) {
    if tau == 0.0 {
        return;
    }
    let k = v.nrows();
    match side {
        Side::Right => {
            for i in 0..c1.nrows() {
                let w = c1[(i, 0)] + (0..k).map(|j| c2[(i, j)] * v[j]).sum::<f64>();
                c1[(i, 0)] -= tau * w;
                for j in 0..k {
                    c2[(i, j)] -= tau * w * v[j];
                }
            }
        }
        _ => {
            for j in 0..c1.ncols() {
                let w = c1[(0, j)] + (0..k).map(|i| c2[(i, j)] * v[i]).sum::<f64>();
                c1[(0, j)] -= tau * w;
                for i in 0..k {
                    c2[(i, j)] -= tau * v[i] * w;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn left_and_right() {
        // tau = 1, v = [1]: H = I - [1 1; 1 1].
        let v = col![1.0];
        let mut c = mat![[1.0, 2.0], [3.0, 5.0]];
        let (c1, c2) = c.as_mut().split_at_row_mut(1);
        dlatzm(Side::Left, v.as_ref(), 1.0, c1, c2);
        assert_eq!(c, mat![[-3.0, -5.0], [-1.0, -2.0]]);
        let mut d = mat![[1.0, 2.0], [3.0, 5.0]];
        let (d1, d2) = d.as_mut().split_at_col_mut(1);
        dlatzm(Side::Right, v.as_ref(), 1.0, d1, d2);
        assert_eq!(d, mat![[-2.0, -1.0], [-5.0, -3.0]]);
    }
}
