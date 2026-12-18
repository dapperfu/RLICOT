//! DLASR: apply a sequence of plane rotations (PIVOT = 'V' only).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::MatMut;

/// Order in which the rotations are applied (Fortran DIRECT = 'F' or 'B').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direct {
    Forward,
    Backward,
}

/// Purpose: apply rotations `P(k)` in planes `(k, k+1)` with cosines `c[k]`,
/// sines `s[k]`: `A <- P A` (`Side::Left`) or `A <- A P^T` (`Side::Right`),
/// where `P = P(z-1)...P(1)` for `Forward`, `P(1)...P(z-1)` for `Backward`.
/// Rationale: only the variable pivot is used by SLICOT callers ported so far.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlasr(side: Side, direct: Direct, c: &[f64], s: &[f64], mut a: MatMut<'_, f64>) {
    let z = if side == Side::Left { a.nrows() } else { a.ncols() };
    if z < 2 {
        return;
    }
    let order: Vec<usize> = match direct {
        Direct::Forward => (0..z - 1).collect(),
        Direct::Backward => (0..z - 1).rev().collect(),
    };
    for j in order {
        let (ct, st) = (c[j], s[j]);
        if ct == 1.0 && st == 0.0 {
            continue;
        }
        if side == Side::Left {
            for i in 0..a.ncols() {
                let t = a[(j + 1, i)];
                a[(j + 1, i)] = ct * t - st * a[(j, i)];
                a[(j, i)] = st * t + ct * a[(j, i)];
            }
        } else {
            for i in 0..a.nrows() {
                let t = a[(i, j + 1)];
                a[(i, j + 1)] = ct * t - st * a[(i, j)];
                a[(i, j)] = st * t + ct * a[(i, j)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn right_forward_backward() {
        let mut a = mat![[1.0, 0.0, 0.0]];
        dlasr(Side::Right, Direct::Forward, &[0.0, 0.0], &[1.0, 1.0], a.as_mut());
        assert_eq!(a, mat![[0.0, 0.0, 1.0]]);
        let mut a = mat![[1.0, 0.0, 0.0]];
        dlasr(Side::Right, Direct::Backward, &[0.0, 0.0], &[1.0, 1.0], a.as_mut());
        assert_eq!(a, mat![[0.0, -1.0, 0.0]]);
        let mut a = mat![[1.0], [0.0]];
        dlasr(Side::Left, Direct::Forward, &[0.0], &[1.0], a.as_mut());
        assert_eq!(a, mat![[0.0], [-1.0]]);
    }
}
