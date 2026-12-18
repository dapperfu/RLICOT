//! DLAEXC: swap adjacent diagonal blocks (orders 1 or 2) of a real Schur
//! form by an orthogonal similarity, ported from reference LAPACK.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlanv2::dlanv2;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::la::dlasy2::dlasy2;
use crate::types::Side;
use faer::{col, Col, MatMut};

/// Rotate rows `i1`, `i2` of `t` over columns `cols`.
fn rot_rows(t: &mut MatMut<'_, f64>, i1: usize, i2: usize, cols: std::ops::Range<usize>, cs: f64, sn: f64) {
    for j in cols {
        let (x, y) = (t[(i1, j)], t[(i2, j)]);
        t[(i1, j)] = cs * x + sn * y;
        t[(i2, j)] = cs * y - sn * x;
    }
}

/// Rotate columns `j1`, `j2` of `t` over rows `rows`.
fn rot_cols(t: &mut MatMut<'_, f64>, j1: usize, j2: usize, rows: std::ops::Range<usize>, cs: f64, sn: f64) {
    for i in rows {
        let (x, y) = (t[(i, j1)], t[(i, j2)]);
        t[(i, j1)] = cs * x + sn * y;
        t[(i, j2)] = cs * y - sn * x;
    }
}

/// Standardize the 2-by-2 block at `j` and apply its rotation.
fn standardize(t: &mut MatMut<'_, f64>, q: &mut Option<MatMut<'_, f64>>, j: usize) {
    let n = t.nrows();
    let r = dlanv2(t[(j, j)], t[(j, j + 1)], t[(j + 1, j)], t[(j + 1, j + 1)]);
    t[(j, j)] = r.a;
    t[(j, j + 1)] = r.b;
    t[(j + 1, j)] = r.c;
    t[(j + 1, j + 1)] = r.d;
    rot_rows(t, j, j + 1, j + 2..n, r.cs, r.sn);
    rot_cols(t, j, j + 1, 0..j, r.cs, r.sn);
    if let Some(q) = q.as_mut() {
        let m = q.nrows();
        rot_cols(q, j, j + 1, 0..m, r.cs, r.sn);
    }
}

/// DLAEXC: swap the blocks `T(j1.., j1..)` of order `n1` and the following
/// one of order `n2` (0-based `j1`). Returns `false` (LAPACK INFO = 1) when
/// the swap was rejected because the result would be too far from Schur
/// form; T and Q are then unchanged. Q, when given, is post-multiplied.
pub fn dlaexc(mut t: MatMut<'_, f64>, mut q: Option<MatMut<'_, f64>>, j1: usize, n1: usize, n2: usize) -> bool {
    let n = t.nrows();
    if n == 0 || n1 == 0 || n2 == 0 || j1 + n1 >= n {
        return true;
    }
    let j2 = j1 + 1;
    let j3 = j1 + 2;
    if n1 == 1 && n2 == 1 {
        let t11 = t[(j1, j1)];
        let t22 = t[(j2, j2)];
        let (cs, sn, _) = dlartg(t[(j1, j2)], t22 - t11);
        rot_rows(&mut t, j1, j2, j3.min(n)..n, cs, sn);
        rot_cols(&mut t, j1, j2, 0..j1, cs, sn);
        t[(j1, j1)] = t22;
        t[(j2, j2)] = t11;
        if let Some(q) = q.as_mut() {
            let m = q.nrows();
            rot_cols(q, j1, j2, 0..m, cs, sn);
        }
        return true;
    }
    let nd = n1 + n2;
    let mut d = t.as_ref().submatrix(j1, j1, nd, nd).to_owned();
    let mut dnorm = 0.0f64;
    for j in 0..nd {
        for i in 0..nd {
            dnorm = dnorm.max(d[(i, j)].abs());
        }
    }
    let eps = f64::EPSILON;
    let smlnum = f64::MIN_POSITIVE / eps;
    let thresh = (10.0 * eps * dnorm).max(smlnum);
    let sy = dlasy2(
        false,
        false,
        -1,
        d.as_ref().submatrix(0, 0, n1, n1),
        d.as_ref().submatrix(n1, n1, n2, n2),
        d.as_ref().submatrix(0, n1, n1, n2),
    );
    let (x, scale) = (sy.x, sy.scale);
    let refl = |u: &Col<f64>, tau: f64, side: Side, m: MatMut<'_, f64>| dlarf(side, u.as_ref(), tau, m);
    if n1 == 1 && n2 == 2 {
        let mut u = col![scale, x[(0, 0)], x[(0, 1)]];
        let mut alpha = u[2];
        let tau = {
            let mut head = Col::<f64>::from_fn(2, |i| u[i]);
            let tau = dlarfg(&mut alpha, head.as_mut());
            u[0] = head[0];
            u[1] = head[1];
            tau
        };
        u[2] = 1.0;
        let t11 = t[(j1, j1)];
        refl(&u, tau, Side::Left, d.as_mut());
        refl(&u, tau, Side::Right, d.as_mut());
        if d[(2, 0)].abs().max(d[(2, 1)].abs()).max((d[(2, 2)] - t11).abs()) > thresh {
            return false;
        }
        refl(&u, tau, Side::Left, t.as_mut().submatrix_mut(j1, j1, 3, n - j1));
        refl(&u, tau, Side::Right, t.as_mut().submatrix_mut(0, j1, j2 + 1, 3));
        t[(j3, j1)] = 0.0;
        t[(j3, j2)] = 0.0;
        t[(j3, j3)] = t11;
        if let Some(q) = q.as_mut() {
            let m = q.nrows();
            refl(&u, tau, Side::Right, q.as_mut().submatrix_mut(0, j1, m, 3));
        }
    } else if n1 == 2 && n2 == 1 {
        let mut u = col![-x[(0, 0)], -x[(1, 0)], scale];
        let mut alpha = u[0];
        let mut tail = Col::<f64>::from_fn(2, |i| u[i + 1]);
        let tau = dlarfg(&mut alpha, tail.as_mut());
        u[1] = tail[0];
        u[2] = tail[1];
        u[0] = 1.0;
        let t33 = t[(j3, j3)];
        refl(&u, tau, Side::Left, d.as_mut());
        refl(&u, tau, Side::Right, d.as_mut());
        if d[(1, 0)].abs().max(d[(2, 0)].abs()).max((d[(0, 0)] - t33).abs()) > thresh {
            return false;
        }
        refl(&u, tau, Side::Right, t.as_mut().submatrix_mut(0, j1, j3 + 1, 3));
        refl(&u, tau, Side::Left, t.as_mut().submatrix_mut(j1, j2, 3, n - j2));
        t[(j1, j1)] = t33;
        t[(j2, j1)] = 0.0;
        t[(j3, j1)] = 0.0;
        if let Some(q) = q.as_mut() {
            let m = q.nrows();
            refl(&u, tau, Side::Right, q.as_mut().submatrix_mut(0, j1, m, 3));
        }
    } else {
        let j4 = j1 + 3;
        let mut u1 = col![-x[(0, 0)], -x[(1, 0)], scale];
        let mut alpha = u1[0];
        let mut tail = Col::<f64>::from_fn(2, |i| u1[i + 1]);
        let tau1 = dlarfg(&mut alpha, tail.as_mut());
        u1[1] = tail[0];
        u1[2] = tail[1];
        u1[0] = 1.0;
        let temp = -tau1 * (x[(0, 1)] + u1[1] * x[(1, 1)]);
        let mut u2 = col![-temp * u1[1] - x[(1, 1)], -temp * u1[2], scale];
        let mut alpha = u2[0];
        let mut tail = Col::<f64>::from_fn(2, |i| u2[i + 1]);
        let tau2 = dlarfg(&mut alpha, tail.as_mut());
        u2[1] = tail[0];
        u2[2] = tail[1];
        u2[0] = 1.0;
        refl(&u1, tau1, Side::Left, d.as_mut().submatrix_mut(0, 0, 3, 4));
        refl(&u1, tau1, Side::Right, d.as_mut().submatrix_mut(0, 0, 4, 3));
        refl(&u2, tau2, Side::Left, d.as_mut().submatrix_mut(1, 0, 3, 4));
        refl(&u2, tau2, Side::Right, d.as_mut().submatrix_mut(0, 1, 4, 3));
        if d[(2, 0)].abs().max(d[(2, 1)].abs()).max(d[(3, 0)].abs()).max(d[(3, 1)].abs()) > thresh {
            return false;
        }
        refl(&u1, tau1, Side::Left, t.as_mut().submatrix_mut(j1, j1, 3, n - j1));
        refl(&u1, tau1, Side::Right, t.as_mut().submatrix_mut(0, j1, j4 + 1, 3));
        refl(&u2, tau2, Side::Left, t.as_mut().submatrix_mut(j2, j1, 3, n - j1));
        refl(&u2, tau2, Side::Right, t.as_mut().submatrix_mut(0, j2, j4 + 1, 3));
        t[(j3, j1)] = 0.0;
        t[(j3, j2)] = 0.0;
        t[(j4, j1)] = 0.0;
        t[(j4, j2)] = 0.0;
        if let Some(q) = q.as_mut() {
            let m = q.nrows();
            refl(&u1, tau1, Side::Right, q.as_mut().submatrix_mut(0, j1, m, 3));
            refl(&u2, tau2, Side::Right, q.as_mut().submatrix_mut(0, j2, m, 3));
        }
    }
    if n2 == 2 {
        standardize(&mut t, &mut q, j1);
    }
    if n1 == 2 {
        standardize(&mut t, &mut q, j1 + n2);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn check(t0: &Mat<f64>, j1: usize, n1: usize, n2: usize) -> Mat<f64> {
        let n = t0.nrows();
        let mut t = t0.clone();
        let mut q = Mat::<f64>::identity(n, n);
        assert!(dlaexc(t.as_mut(), Some(q.as_mut()), j1, n1, n2));
        let r: Mat<f64> = &q * &t * q.transpose();
        for i in 0..n {
            for j in 0..n {
                assert!((r[(i, j)] - t0[(i, j)]).abs() < 1e-12, "({i},{j})");
            }
        }
        t
    }

    #[test]
    fn swaps() {
        let t0 = mat![[1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 6.0, 7.0], [0.0, 0.0, 8.0, 9.0], [0.0, 0.0, 0.0, 2.0]];
        let t = check(&t0, 1, 1, 1);
        assert!((t[(1, 1)] - 8.0).abs() < 1e-14 && (t[(2, 2)] - 5.0).abs() < 1e-14);
        // 1x1 then 2x2 (complex pair 3 +- 2i at rows 1..3).
        let t0 = mat![[1.0, 2.0, 3.0, 4.0], [0.0, 3.0, 4.0, 7.0], [0.0, -1.0, 3.0, 9.0], [0.0, 0.0, 0.0, 2.0]];
        let t = check(&t0, 0, 1, 2);
        assert_eq!(t[(2, 1)], 0.0);
        assert!((t[(0, 0)] - 3.0).abs() < 1e-12 && (t[(2, 2)] - 1.0).abs() < 1e-12);
        // 2x2 then 1x1.
        let t = check(&t0, 1, 2, 1);
        assert!((t[(1, 1)] - 2.0).abs() < 1e-12 && t[(2, 1)] == 0.0);
        // 2x2 then 2x2.
        let t0 = mat![[1.0, 2.0, 3.0, 4.0], [-2.0, 1.0, 6.0, 7.0], [0.0, 0.0, 5.0, 9.0], [0.0, 0.0, -1.0, 5.0]];
        let t = check(&t0, 0, 2, 2);
        assert!((t[(0, 0)] - 5.0).abs() < 1e-12 && (t[(3, 3)] - 1.0).abs() < 1e-12);
        assert_eq!(t[(2, 0)], 0.0);
    }
}
