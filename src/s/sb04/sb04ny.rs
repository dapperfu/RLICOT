//! SB04NY: solve a Hessenberg system with one right-hand side (SSS-SB04NY).
//! Reference: Req: SSS-SB04NY, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::drot::drot;
use crate::la::dtrcon::{dtrcon, Norm};
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, Mat, MatMut, MatRef};

/// Processing mode of SB04NX/SB04NY (RC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rc {
    /// Row transformations ('R'): solves `H x = d`.
    Row,
    /// Column transformations ('C'): solves `H^T x = d`.
    Column,
}

/// DROT on rows `i` (x) and `k` (y) of `w`, over `n` columns from `c0`.
pub(crate) fn rot_rows(w: MatMut<'_, f64>, i: usize, k: usize, c0: usize, n: usize, c: f64, s: f64) {
    let (x, y) = w.subcols_mut(c0, n).two_rows_mut(i, k);
    drot(x.transpose_mut(), y.transpose_mut(), c, s);
}

/// DROT on columns `j` (x) and `k` (y) of `w`, over `n` rows from `r0`.
pub(crate) fn rot_cols(w: MatMut<'_, f64>, j: usize, k: usize, r0: usize, n: usize, c: f64, s: f64) {
    rot_rows(w.transpose_mut(), j, k, r0, n, c, s);
}

/// DROT on entries `i` (x) and `k` (y) of `d`.
pub(crate) fn rot_vec(d: &mut ColMut<'_, f64>, i: usize, k: usize, c: f64, s: f64) {
    let (x, y) = (d[i], d[k]);
    d[i] = c * x + s * y;
    d[k] = c * y - s * x;
}

/// Shared tail of SB04NX/SB04NY: condition test of the triangular `w`,
/// then the triangular solve.
pub(crate) fn tri_solve(ul: Uplo, rc: Rc, w: MatRef<'_, f64>, d: ColMut<'_, f64>, tol: f64) -> Result<()> {
    let rcond = dtrcon(Norm::One, ul, Diag::NonUnit, w);
    if rcond <= tol {
        return Err(Error::Computation { info: 1, reason: "Hessenberg matrix numerically singular" });
    }
    let trans = if rc == Rc::Row { Trans::No } else { Trans::Yes };
    dtrsv(ul, trans, Diag::NonUnit, w, d);
    Ok(())
}

/// SB04NY: solve `H x = d` (`Rc::Row`) or `H^T x = d` (`Rc::Column`) for
/// `H = A + lambda I`, with `a` an `m`-by-`m` upper or lower Hessenberg
/// matrix (entries outside the Hessenberg pattern are not referenced).
/// `H` is reduced to triangular form by Givens rotations; `d` is
/// overwritten by the solution.
///
/// If the reciprocal condition estimate of the triangular factor is
/// `<= tol`, returns `Error::Computation` with INFO = 1 (then `d` holds the
/// rotated right-hand side).
pub fn sb04ny(rc: Rc, ul: Uplo, a: MatRef<'_, f64>, lambda: f64, mut d: ColMut<'_, f64>, tol: f64) -> Result<()> {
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
    for j in 0..m {
        let rows = match ul {
            Uplo::Upper => 0..(j + 2).min(m),
            Uplo::Lower => j.saturating_sub(1)..m,
        };
        for i in rows {
            w[(i, j)] = a[(i, j)];
        }
        w[(j, j)] += lambda;
    }
    match (ul, rc) {
        (Uplo::Upper, Rc::Row) => {
            for j in 0..m - 1 {
                if w[(j + 1, j)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j)], w[(j + 1, j)]);
                    w[(j, j)] = r;
                    w[(j + 1, j)] = 0.0;
                    rot_rows(w.as_mut(), j, j + 1, j + 1, m - 1 - j, c, s);
                    rot_vec(&mut d, j, j + 1, c, s);
                }
            }
        }
        (Uplo::Upper, Rc::Column) => {
            for q in (1..m).rev() {
                if w[(q, q - 1)] != 0.0 {
                    let (c, s, r) = dlartg(w[(q, q)], w[(q, q - 1)]);
                    w[(q, q)] = r;
                    w[(q, q - 1)] = 0.0;
                    rot_cols(w.as_mut(), q, q - 1, 0, q, c, s);
                    rot_vec(&mut d, q, q - 1, c, s);
                }
            }
        }
        (Uplo::Lower, Rc::Row) => {
            for q in (1..m).rev() {
                if w[(q - 1, q)] != 0.0 {
                    let (c, s, r) = dlartg(w[(q, q)], w[(q - 1, q)]);
                    w[(q, q)] = r;
                    w[(q - 1, q)] = 0.0;
                    rot_rows(w.as_mut(), q, q - 1, 0, q, c, s);
                    rot_vec(&mut d, q, q - 1, c, s);
                }
            }
        }
        (Uplo::Lower, Rc::Column) => {
            for j in 0..m - 1 {
                if w[(j, j + 1)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j)], w[(j, j + 1)]);
                    w[(j, j)] = r;
                    w[(j, j + 1)] = 0.0;
                    rot_cols(w.as_mut(), j, j + 1, j + 1, m - 1 - j, c, s);
                    rot_vec(&mut d, j, j + 1, c, s);
                }
            }
        }
    }
    tri_solve(ul, rc, w.as_ref(), d, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Col;

    fn hess(ul: Uplo, m: usize) -> Mat<f64> {
        Mat::from_fn(m, m, |i, j| {
            let inside = if ul == Uplo::Upper { i <= j + 1 } else { j <= i + 1 };
            if inside { ((3 * i + 5 * j) % 7) as f64 - 3.0 } else { f64::NAN }
        })
    }

    #[test]
    fn solves_all_modes() {
        let m = 5;
        let lambda = 0.75;
        for ul in [Uplo::Upper, Uplo::Lower] {
            let a = hess(ul, m);
            let h = Mat::from_fn(m, m, |i, j| {
                let v = if a[(i, j)].is_nan() { 0.0 } else { a[(i, j)] };
                v + if i == j { lambda } else { 0.0 }
            });
            for rc in [Rc::Row, Rc::Column] {
                let op = if rc == Rc::Row { h.clone() } else { h.transpose().to_owned() };
                let x = Col::from_fn(m, |i| i as f64 - 1.5);
                let mut d: Col<f64> = &op * &x;
                sb04ny(rc, ul, a.as_ref(), lambda, d.as_mut(), 1e-12).unwrap();
                for i in 0..m {
                    assert!((d[i] - x[i]).abs() < 1e-12, "{ul:?} {rc:?} {i}");
                }
            }
        }
    }

    #[test]
    fn singular() {
        let a = Mat::from_fn(2, 2, |_, _| 1.0);
        let mut d = Col::from_fn(2, |_| 1.0);
        let r = sb04ny(Rc::Row, Uplo::Upper, a.as_ref(), 0.0, d.as_mut(), 1e-12);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        assert!(sb04ny(Rc::Row, Uplo::Upper, Mat::zeros(0, 0).as_ref(), 1.0, Col::zeros(0).as_mut(), 0.0).is_ok());
    }
}
