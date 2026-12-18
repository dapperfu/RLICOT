//! SB04RY: solve a Hessenberg system `(I + lambda*A) x = d` (or its
//! transpose) with one right-hand side (SSS-SB04RY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::dtrcon::{dtrcon, Norm};
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, Mat, MatRef};

/// Fortran RC: whether row or column transformations are applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowCol {
    /// 'R': row transformations; solves `(I + lambda*A) x = d`.
    Rows,
    /// 'C': column transformations; solves `(I + lambda*A)' x = d`.
    Columns,
}

/// Apply the rotation `[c s; -s c]` to the pairs `(w[p1(k)], w[p2(k)])`, `k < count`.
fn rot(
    w: &mut Mat<f64>,
    count: usize,
    p1: impl Fn(usize) -> (usize, usize),
    p2: impl Fn(usize) -> (usize, usize),
    c: f64,
    s: f64,
) {
    for k in 0..count {
        let (x, y) = (w[p1(k)], w[p2(k)]);
        w[p1(k)] = c * x + s * y;
        w[p2(k)] = c * y - s * x;
    }
}

fn rot_d(d: &mut ColMut<'_, f64>, i: usize, j: usize, c: f64, s: f64) {
    let (x, y) = (d[i], d[j]);
    d[i] = c * x + s * y;
    d[j] = c * y - s * x;
}

/// SB04RY: overwrite `d` with the solution of `H x = d` (`RowCol::Rows`) or
/// `H' x = d` (`RowCol::Columns`), where `H = I + lambda * A` and `a` is upper
/// or lower Hessenberg (`ul`). Entries of `a` outside the Hessenberg pattern
/// are not referenced. `H` is reduced to triangular form by Givens rotations;
/// fails with INFO = 1 when the reciprocal 1-norm condition estimate of the
/// triangular factor is `<= tol`, in which case `d` holds the rotated
/// right-hand side.
/// Reference: Req: SSS-SB04RY, plans/20261218_173616_complete-slicot-port.md
pub fn sb04ry(rc: RowCol, ul: Uplo, a: MatRef<'_, f64>, lambda: f64, mut d: ColMut<'_, f64>, tol: f64) -> Result<()> {
    let m = a.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if d.nrows() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 {
        return Ok(());
    }
    let mut w = Mat::<f64>::zeros(m, m);
    let trans = if rc == RowCol::Rows { Trans::No } else { Trans::Yes };
    if ul == Uplo::Upper {
        for j in 0..m {
            for i in 0..(j + 2).min(m) {
                w[(i, j)] = lambda * a[(i, j)];
            }
            w[(j, j)] += 1.0;
        }
        if rc == RowCol::Rows {
            for j in 0..m - 1 {
                if w[(j + 1, j)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j)], w[(j + 1, j)]);
                    w[(j, j)] = r;
                    w[(j + 1, j)] = 0.0;
                    rot(&mut w, m - j - 1, |k| (j, j + 1 + k), |k| (j + 1, j + 1 + k), c, s);
                    rot_d(&mut d, j, j + 1, c, s);
                }
            }
        } else {
            for mj in (0..m - 1).rev() {
                if w[(mj + 1, mj)] != 0.0 {
                    let (c, s, r) = dlartg(w[(mj + 1, mj + 1)], w[(mj + 1, mj)]);
                    w[(mj + 1, mj + 1)] = r;
                    w[(mj + 1, mj)] = 0.0;
                    rot(&mut w, mj + 1, |k| (k, mj + 1), |k| (k, mj), c, s);
                    rot_d(&mut d, mj + 1, mj, c, s);
                }
            }
        }
    } else {
        for j in 0..m {
            for i in j.saturating_sub(1)..m {
                w[(i, j)] = lambda * a[(i, j)];
            }
            w[(j, j)] += 1.0;
        }
        if rc == RowCol::Rows {
            for mj in (0..m - 1).rev() {
                if w[(mj, mj + 1)] != 0.0 {
                    let (c, s, r) = dlartg(w[(mj + 1, mj + 1)], w[(mj, mj + 1)]);
                    w[(mj + 1, mj + 1)] = r;
                    w[(mj, mj + 1)] = 0.0;
                    rot(&mut w, mj + 1, |k| (mj + 1, k), |k| (mj, k), c, s);
                    rot_d(&mut d, mj + 1, mj, c, s);
                }
            }
        } else {
            for j in 0..m - 1 {
                if w[(j, j + 1)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j)], w[(j, j + 1)]);
                    w[(j, j)] = r;
                    w[(j, j + 1)] = 0.0;
                    rot(&mut w, m - j - 1, |k| (j + 1 + k, j), |k| (j + 1 + k, j + 1), c, s);
                    rot_d(&mut d, j, j + 1, c, s);
                }
            }
        }
    }
    let rcond = dtrcon(Norm::One, ul, Diag::NonUnit, w.as_ref());
    if rcond <= tol {
        return Err(Error::Computation { info: 1, reason: "the Hessenberg matrix is numerically singular" });
    }
    dtrsv(ul, trans, Diag::NonUnit, w.as_ref(), d);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Col, Mat};

    fn hess(ul: Uplo) -> Mat<f64> {
        let full = mat![[4.0, 1.0, 2.0, -1.0], [3.0, 5.0, 1.0, 2.0], [1.0, -2.0, 6.0, 1.0], [2.0, 1.0, 3.0, 7.0]];
        Mat::from_fn(4, 4, |i, j| {
            let inside = if ul == Uplo::Upper { i <= j + 1 } else { j <= i + 1 };
            if inside { full[(i, j)] } else { f64::NAN }
        })
    }

    #[test]
    fn solves_all_modes() {
        let d0 = Col::from_fn(4, |i| i as f64 - 1.5);
        let lambda = 0.5;
        for ul in [Uplo::Upper, Uplo::Lower] {
            let a = hess(ul);
            let h = Mat::from_fn(4, 4, |i, j| {
                let v = if a[(i, j)].is_nan() { 0.0 } else { lambda * a[(i, j)] };
                v + if i == j { 1.0 } else { 0.0 }
            });
            for rc in [RowCol::Rows, RowCol::Columns] {
                let mut x = d0.clone();
                sb04ry(rc, ul, a.as_ref(), lambda, x.as_mut(), 1e-12).unwrap();
                let op = if rc == RowCol::Rows { h.clone() } else { h.transpose().to_owned() };
                let r: Col<f64> = &op * &x - &d0;
                assert!(r.norm_max() < 1e-13, "{ul:?} {rc:?}");
            }
        }
    }

    #[test]
    fn singular() {
        // lambda * A = -I makes H zero.
        let a = Mat::<f64>::identity(2, 2);
        let mut d = Col::<f64>::ones(2);
        let e = sb04ry(RowCol::Rows, Uplo::Upper, a.as_ref(), -1.0, d.as_mut(), 1e-10);
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
        let mut d = Col::<f64>::zeros(0);
        sb04ry(RowCol::Rows, Uplo::Upper, Mat::<f64>::zeros(0, 0).as_ref(), 1.0, d.as_mut(), 0.0).unwrap();
    }
}
