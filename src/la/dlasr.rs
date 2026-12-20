//! DLASR: apply a sequence of plane rotations to a matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Side;
use crate::la::simd;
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
/// Rationale: Right rotates pairs of contiguous columns elementwise; Left
/// applies the whole sequence down each contiguous column, which keeps every
/// element's operation order, so both round as LAPACK does.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn dlasr(side: Side, pivot: Pivot, direct: Direct, c: &[f64], s: &[f64], mut a: MatMut<'_, f64>) {
    assert!(side != Side::Both, "dlasr: Side::Both is not a valid side");
    let (m, n) = match side {
        Side::Left => (a.ncols(), a.nrows()),
        _ => (a.nrows(), a.ncols()),
    };
    if m == 0 || n <= 1 {
        return;
    }
    // Rotation k acts on plane (x, y): x' = s y + c x, y' = c y - s x.
    let plane = |k: usize| match pivot {
        Pivot::Variable => (k, k + 1),
        Pivot::Top => (0, k + 1),
        Pivot::Bottom => (k, n - 1),
    };
    let order: Vec<usize> = match direct {
        Direct::Forward => (0..n - 1).collect(),
        Direct::Backward => (0..n - 1).rev().collect(),
    };
    let order: Vec<usize> = order.into_iter().filter(|&k| !(c[k] == 1.0 && s[k] == 0.0)).collect();
    if side == Side::Left {
        for j in 0..m {
            simd::with_mat_col(a.as_mut(), j, |col| {
                for &k in &order {
                    let (p, q) = plane(k);
                    let (x, y) = (col[p], col[q]);
                    col[p] = s[k] * y + c[k] * x;
                    col[q] = c[k] * y - s[k] * x;
                }
            });
        }
    } else {
        for &k in &order {
            let (p, q) = plane(k);
            let (left, right) = a.as_mut().split_at_col_mut(q);
            let (ct, st) = (c[k], s[k]);
            simd::with_col_mut(left.col_mut(p), |xs| {
                simd::with_col_mut(right.col_mut(0), |ys| {
                    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
                        let t = *y;
                        *y = ct * t - st * *x;
                        *x = st * t + ct * *x;
                    }
                })
            });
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
