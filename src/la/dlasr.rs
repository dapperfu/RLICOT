//! DLASR: apply a sequence of plane rotations to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use faer::MatMut;

/// Plane of each rotation (Fortran PIVOT = 'V', 'T', 'B').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pivot {
    Variable,
    Top,
    Bottom,
}

/// Order of application (Fortran DIRECT = 'F', 'B').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direct {
    Forward,
    Backward,
}

/// Purpose: DLASR: `a = P a` (`Side::Left`) or `a = a P'` (`Side::Right`) for
/// the rotations `(c[k], s[k])` in planes chosen by `pivot`, applied in order `direct`.
/// Rationale: The left case is the right case on the transpose, as in LAPACK.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlasr(side: Side, pivot: Pivot, direct: Direct, c: &[f64], s: &[f64], a: MatMut<'_, f64>) {
    let mut a = match side {
        Side::Left => a.transpose_mut(),
        Side::Right => a,
        Side::Both => panic!("dlasr: Side::Both is not a valid side"),
    };
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n <= 1 {
        return;
    }
    let order: Vec<usize> = match direct {
        Direct::Forward => (0..n - 1).collect(),
        Direct::Backward => (0..n - 1).rev().collect(),
    };
    for k in order {
        let (ct, st) = (c[k], s[k]);
        if ct == 1.0 && st == 0.0 {
            continue;
        }
        for i in 0..m {
            match pivot {
                Pivot::Variable => {
                    let t = a[(i, k + 1)];
                    a[(i, k + 1)] = ct * t - st * a[(i, k)];
                    a[(i, k)] = st * t + ct * a[(i, k)];
                }
                Pivot::Top => {
                    let t = a[(i, k + 1)];
                    a[(i, k + 1)] = ct * t - st * a[(i, 0)];
                    a[(i, 0)] = st * t + ct * a[(i, 0)];
                }
                Pivot::Bottom => {
                    let t = a[(i, k)];
                    a[(i, k)] = st * a[(i, n - 1)] + ct * t;
                    a[(i, n - 1)] = ct * a[(i, n - 1)] - st * t;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn left_is_transpose_of_right_and_orthogonal() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let (c, s) = ([0.6, 0.8], [0.8, -0.6]);
        for p in [Pivot::Variable, Pivot::Top, Pivot::Bottom] {
            for d in [Direct::Forward, Direct::Backward] {
                let mut l = a0.clone();
                dlasr(Side::Left, p, d, &c, &s, l.as_mut());
                let mut r = a0.transpose().to_owned();
                dlasr(Side::Right, p, d, &c, &s, r.as_mut());
                assert!((&l - r.transpose()).norm_max() < 1e-14);
                assert!((l.norm_l2() - a0.norm_l2()).abs() < 1e-12);
            }
        }
        // One Variable rotation on columns 0, 1.
        let mut x = mat![[1.0, 0.0]];
        dlasr(Side::Right, Pivot::Variable, Direct::Forward, &[0.6], &[0.8], x.as_mut());
        assert!((&x - mat![[0.6, -0.8]]).norm_max() < 1e-15);
    }
}
