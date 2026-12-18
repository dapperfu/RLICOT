//! SB04NX: solve a Hessenberg system with two offdiagonals and two
//! right-hand sides (SSS-SB04NX).
//! Reference: Req: SSS-SB04NX, plans/20261218_173616_complete-slicot-port.md

use super::sb04ny::{rot_cols, rot_rows, rot_vec, tri_solve, Rc};
use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::types::Uplo;
use faer::{ColMut, Mat, MatRef};

/// SB04NX: solve `H x = d` (`Rc::Row`) or `H^T x = d` (`Rc::Column`) for the
/// `2m`-by-`2m` matrix `H = A ⊗ I_2 + I_m ⊗ [λ1 λ2; λ3 λ4]`, with `a` an
/// `m`-by-`m` upper or lower Hessenberg matrix (entries outside the
/// Hessenberg pattern are not referenced). `d` holds the two right-hand
/// sides stored row-wise (interleaved, length `2m`, as built by SB04NV) and
/// is overwritten by the two solutions in the same layout.
///
/// If the reciprocal condition estimate of the triangular factor is
/// `<= tol`, returns `Error::Computation` with INFO = 1.
#[allow(clippy::too_many_arguments)]
pub fn sb04nx(
    rc: Rc,
    ul: Uplo,
    a: MatRef<'_, f64>,
    lambd1: f64,
    lambd2: f64,
    lambd3: f64,
    lambd4: f64,
    mut d: ColMut<'_, f64>,
    tol: f64,
) -> Result<()> {
    let m = a.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if d.nrows() != 2 * m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 {
        return Ok(());
    }
    let m2 = 2 * m;
    let mut w = Mat::<f64>::zeros(m2, m2);
    for j in 0..m {
        let rows = match ul {
            Uplo::Upper => 0..(j + 2).min(m),
            Uplo::Lower => j.saturating_sub(1)..m,
        };
        for l in rows {
            w[(2 * l, 2 * j)] = a[(l, j)];
            w[(2 * l + 1, 2 * j + 1)] = a[(l, j)];
        }
        w[(2 * j, 2 * j)] += lambd1;
        w[(2 * j + 1, 2 * j)] = lambd3;
        w[(2 * j, 2 * j + 1)] = lambd2;
        w[(2 * j + 1, 2 * j + 1)] += lambd4;
    }
    match (ul, rc) {
        (Uplo::Upper, Rc::Row) => {
            for j in 0..m2 - 1 {
                let n = m2 - 1 - j;
                if j < m2 - 2 && w[(j + 2, j)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j + 1, j)], w[(j + 2, j)]);
                    w[(j + 1, j)] = r;
                    w[(j + 2, j)] = 0.0;
                    rot_rows(w.as_mut(), j + 1, j + 2, j + 1, n, c, s);
                    rot_vec(&mut d, j + 1, j + 2, c, s);
                }
                if w[(j + 1, j)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j)], w[(j + 1, j)]);
                    w[(j, j)] = r;
                    w[(j + 1, j)] = 0.0;
                    rot_rows(w.as_mut(), j, j + 1, j + 1, n, c, s);
                    rot_vec(&mut d, j, j + 1, c, s);
                }
            }
        }
        (Uplo::Upper, Rc::Column) => {
            for q in (1..m2).rev() {
                if q > 1 && w[(q, q - 2)] != 0.0 {
                    let (c, s, r) = dlartg(w[(q, q - 1)], w[(q, q - 2)]);
                    w[(q, q - 1)] = r;
                    w[(q, q - 2)] = 0.0;
                    rot_cols(w.as_mut(), q - 1, q - 2, 0, q, c, s);
                    rot_vec(&mut d, q - 1, q - 2, c, s);
                }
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
            for q in (1..m2).rev() {
                if q > 1 && w[(q - 2, q)] != 0.0 {
                    let (c, s, r) = dlartg(w[(q - 1, q)], w[(q - 2, q)]);
                    w[(q - 1, q)] = r;
                    w[(q - 2, q)] = 0.0;
                    rot_rows(w.as_mut(), q - 1, q - 2, 0, q, c, s);
                    rot_vec(&mut d, q - 1, q - 2, c, s);
                }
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
            for j in 0..m2 - 1 {
                let n = m2 - 1 - j;
                if j < m2 - 2 && w[(j, j + 2)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j + 1)], w[(j, j + 2)]);
                    w[(j, j + 1)] = r;
                    w[(j, j + 2)] = 0.0;
                    rot_cols(w.as_mut(), j + 1, j + 2, j + 1, n, c, s);
                    rot_vec(&mut d, j + 1, j + 2, c, s);
                }
                if w[(j, j + 1)] != 0.0 {
                    let (c, s, r) = dlartg(w[(j, j)], w[(j, j + 1)]);
                    w[(j, j)] = r;
                    w[(j, j + 1)] = 0.0;
                    rot_cols(w.as_mut(), j, j + 1, j + 1, n, c, s);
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

    #[test]
    fn solves_all_modes() {
        let m = 4;
        let l = [0.5, -1.25, 2.0, 0.75];
        for ul in [Uplo::Upper, Uplo::Lower] {
            let a = Mat::from_fn(m, m, |i, j| {
                let inside = if ul == Uplo::Upper { i <= j + 1 } else { j <= i + 1 };
                if inside { ((3 * i + 5 * j) % 7) as f64 - 3.0 } else { f64::NAN }
            });
            let h = Mat::from_fn(2 * m, 2 * m, |p, q| {
                let (i, r, j, s) = (p / 2, p % 2, q / 2, q % 2);
                let av = if a[(i, j)].is_nan() { 0.0 } else { a[(i, j)] };
                (if r == s { av } else { 0.0 }) + if i == j { l[2 * r + s] } else { 0.0 }
            });
            for rc in [Rc::Row, Rc::Column] {
                let op = if rc == Rc::Row { h.clone() } else { h.transpose().to_owned() };
                let x = Col::from_fn(2 * m, |i| i as f64 * 0.5 - 1.0);
                let mut d: Col<f64> = &op * &x;
                sb04nx(rc, ul, a.as_ref(), l[0], l[1], l[2], l[3], d.as_mut(), 1e-12).unwrap();
                for i in 0..2 * m {
                    assert!((d[i] - x[i]).abs() < 1e-11, "{ul:?} {rc:?} {i}");
                }
            }
        }
    }

    #[test]
    fn singular() {
        let a = Mat::<f64>::zeros(1, 1);
        let mut d = Col::from_fn(2, |_| 1.0);
        let r = sb04nx(Rc::Column, Uplo::Lower, a.as_ref(), 1.0, 1.0, 1.0, 1.0, d.as_mut(), 1e-12);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
    }
}
