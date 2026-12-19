//! SB04RX: solve a quasi-Hessenberg system with two right-hand sides (SSS-SB04RX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::drot::drot;
use crate::la::dtrcon::{dtrcon, Norm};
use crate::la::dtrsv::dtrsv;
use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, Mat, MatRef};

/// Processing direction of SB04RX (Fortran RC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb04rxRc {
    /// 'R': row transformations are applied.
    Row,
    /// 'C': column transformations are applied.
    Column,
}

/// SB04RX: solve the `2m x 2m` quasi-Hessenberg system (Hessenberg form
/// plus two consecutive offdiagonals) `(I + kron(A, L)) x = d`, where `A` is
/// the `m x m` Hessenberg matrix `a` (`uplo` says upper or lower) and
/// `L = [lambd1 lambd2; lambd3 lambd4]`. `d` (length `2m`, the two
/// right-hand sides stored row-wise) is overwritten by the solution.
///
/// The system is reduced to triangular form by Givens rotations (rows for
/// `Sb04rxRc::Row`, columns for `Sb04rxRc::Column`). If the reciprocal 1-norm condition
/// estimate of the triangular factor is `<= tol`, the matrix is treated as
/// singular: `Error::Computation` (INFO = 1) is returned and the solve is
/// not done (`d` then holds the rotated right-hand side).
#[allow(clippy::too_many_arguments)]
pub fn sb04rx(
    rc: Sb04rxRc,
    uplo: Uplo,
    a: MatRef<'_, f64>,
    lambd1: f64,
    lambd2: f64,
    lambd3: f64,
    lambd4: f64,
    d: &mut [f64],
    tol: f64,
) -> Result<()> {
    let m = a.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if d.len() < 2 * m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 {
        return Ok(());
    }
    let m2 = 2 * m;
    let mut w = Mat::<f64>::zeros(m2, m2);
    // Build I + kron(A, L) on the Hessenberg pattern of A (1-based indices).
    for j in 1..=m {
        let rows = match uplo {
            Uplo::Upper => 1..=m.min(j + 1),
            Uplo::Lower => (j.max(2) - 1)..=m,
        };
        for i in rows {
            let v = a[(i - 1, j - 1)];
            w[(2 * i - 2, 2 * j - 2)] = lambd1 * v;
            w[(2 * i - 1, 2 * j - 2)] = lambd3 * v;
            w[(2 * i - 2, 2 * j - 1)] = lambd2 * v;
            w[(2 * i - 1, 2 * j - 1)] = lambd4 * v;
        }
        w[(2 * j - 2, 2 * j - 2)] += 1.0;
        w[(2 * j - 1, 2 * j - 1)] += 1.0;
    }

    // Annihilate W(zr, zc) by rotating it into W(pr, pc). For row rotations
    // rows (pr, zr) are rotated over columns start..start+count; for column
    // rotations columns (pc, zc) over rows start..start+count (1-based).
    let step = |w: &mut Mat<f64>, d: &mut [f64], rows: bool, p: (usize, usize), z: (usize, usize), start: usize, count: usize| {
        if w[(z.0 - 1, z.1 - 1)] == 0.0 {
            return;
        }
        let (c, s, r) = dlartg(w[(p.0 - 1, p.1 - 1)], w[(z.0 - 1, z.1 - 1)]);
        w[(p.0 - 1, p.1 - 1)] = r;
        w[(z.0 - 1, z.1 - 1)] = 0.0;
        let (ip, iz) = if rows { (p.0, z.0) } else { (p.1, z.1) };
        if rows {
            let (x, y) = w.as_mut().two_rows_mut(ip - 1, iz - 1);
            drot(
                x.subcols_mut(start - 1, count).transpose_mut(),
                y.subcols_mut(start - 1, count).transpose_mut(),
                c,
                s,
            );
        } else {
            let (x, y) = w.as_mut().two_cols_mut(ip - 1, iz - 1);
            drot(x.subrows_mut(start - 1, count), y.subrows_mut(start - 1, count), c, s);
        }
        let (dp, dz) = (d[ip - 1], d[iz - 1]);
        d[ip - 1] = c * dp + s * dz;
        d[iz - 1] = c * dz - s * dp;
    };

    let trans = match rc {
        Sb04rxRc::Row => Trans::No,
        Sb04rxRc::Column => Trans::Yes,
    };
    for j in 1..m2 {
        let mj = m2 - j;
        let first = j % 2 == 1 && j + 2 < m2;
        let second = j + 1 < m2;
        match (uplo, rc) {
            (Uplo::Upper, Sb04rxRc::Row) => {
                if first {
                    step(&mut w, d, true, (j + 2, j), (j + 3, j), j + 1, mj);
                }
                if second {
                    step(&mut w, d, true, (j + 1, j), (j + 2, j), j + 1, mj);
                }
                step(&mut w, d, true, (j, j), (j + 1, j), j + 1, mj);
            }
            (Uplo::Upper, Sb04rxRc::Column) => {
                if first {
                    step(&mut w, d, false, (mj + 1, mj - 1), (mj + 1, mj - 2), 1, mj);
                }
                if second {
                    step(&mut w, d, false, (mj + 1, mj), (mj + 1, mj - 1), 1, mj);
                }
                step(&mut w, d, false, (mj + 1, mj + 1), (mj + 1, mj), 1, mj);
            }
            (Uplo::Lower, Sb04rxRc::Row) => {
                if first {
                    step(&mut w, d, true, (mj - 1, mj + 1), (mj - 2, mj + 1), 1, mj);
                }
                if second {
                    step(&mut w, d, true, (mj, mj + 1), (mj - 1, mj + 1), 1, mj);
                }
                step(&mut w, d, true, (mj + 1, mj + 1), (mj, mj + 1), 1, mj);
            }
            (Uplo::Lower, Sb04rxRc::Column) => {
                if first {
                    step(&mut w, d, false, (j, j + 2), (j, j + 3), j + 1, mj);
                }
                if second {
                    step(&mut w, d, false, (j, j + 1), (j, j + 2), j + 1, mj);
                }
                step(&mut w, d, false, (j, j), (j, j + 1), j + 1, mj);
            }
        }
    }

    let rcond = dtrcon(Norm::One, uplo, Diag::NonUnit, w.as_ref());
    if rcond <= tol {
        return Err(Error::Computation { info: 1, reason: "quasi-Hessenberg matrix is numerically singular" });
    }
    dtrsv(uplo, trans, Diag::NonUnit, w.as_ref(), ColMut::from_slice_mut(&mut d[..m2]));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// Dense I + kron(A, L) with L = [l1 l2; l3 l4].
    fn dense(a: &Mat<f64>, l: [f64; 4]) -> Mat<f64> {
        let m = a.nrows();
        Mat::from_fn(2 * m, 2 * m, |i, j| {
            let li = l[2 * (i % 2) + j % 2];
            a[(i / 2, j / 2)] * li + if i == j { 1.0 } else { 0.0 }
        })
    }

    #[test]
    fn all_modes() {
        let up = mat![[1.0, 2.0, -1.0, 0.5], [0.3, -2.0, 1.0, 1.5], [0.0, 0.7, 0.4, -1.0], [0.0, 0.0, 1.2, 0.9]];
        let l = [0.5, -1.0, 0.25, 2.0];
        let b: Vec<f64> = (0..8).map(|i| i as f64 - 3.0).collect();
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let a = if uplo == Uplo::Upper { up.clone() } else { up.transpose().to_owned() };
            for rc in [Sb04rxRc::Row, Sb04rxRc::Column] {
                let mut d = b.clone();
                sb04rx(rc, uplo, a.as_ref(), l[0], l[1], l[2], l[3], &mut d, 1e-12).unwrap();
                // Row processing solves M x = b, column processing solves M^T x = b.
                let mm = dense(&a, l);
                let op = if rc == Sb04rxRc::Row { mm } else { mm.transpose().to_owned() };
                for i in 0..8 {
                    let r: f64 = (0..8).map(|k| op[(i, k)] * d[k]).sum::<f64>() - b[i];
                    assert!(r.abs() < 1e-12, "{uplo:?} {rc:?} {i} {r}");
                }
            }
        }
    }

    #[test]
    fn singular_and_args() {
        // A = -I and L = I make I + kron(A, L) zero.
        let a = mat![[-1.0, 0.0], [0.0, -1.0]];
        let mut d = vec![1.0; 4];
        let r = sb04rx(Sb04rxRc::Row, Uplo::Upper, a.as_ref(), 1.0, 0.0, 0.0, 1.0, &mut d, 1e-10);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        let mut short = vec![0.0; 3];
        assert_eq!(
            sb04rx(Sb04rxRc::Row, Uplo::Upper, a.as_ref(), 1.0, 0.0, 0.0, 1.0, &mut short, 0.0),
            Err(Error::IllegalArgument("D"))
        );
        let z = Mat::<f64>::zeros(0, 0);
        assert_eq!(sb04rx(Sb04rxRc::Column, Uplo::Lower, z.as_ref(), 1.0, 0.0, 0.0, 1.0, &mut [], 0.0), Ok(()));
    }
}
