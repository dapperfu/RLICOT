//! MB04TT: row-compress Aj while keeping Ej in column echelon form; one step
//! of Beelen's Algorithm 3.2.1 (SSS-MB04TT).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::drotg::drotg;
use faer::MatMut;

/// MB04TT: with `Aj = A(ifira..m, ifica..ifica+nca)` and
/// `Ej = E(ifira..m, ifica+nca..n)` (0-based starts, `a`, `e` m x n, `E` in
/// column echelon form), row-compress `Aj` by row rotations (column pivoting)
/// while restoring the echelon form of `E` by column rotations. Row
/// rotations update the m x m `q` and column rotations the n x n `z` when given.
///
/// `istair` (length m) describes the echelon form of `E` with 1-based column
/// numbers as in the Fortran: `+j` if boundary element `E(i,j)` is a corner
/// point, `-j` if not. It is updated on exit. Entries of `Aj` whose column
/// maxima fall below `tol` are taken as zero. Returns the numerical rank of `Aj`.
pub fn mb04tt(
    ifira: usize,
    ifica: usize,
    nca: usize,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    mut z: Option<MatMut<'_, f64>>,
    istair: &mut [isize],
    tol: f64,
) -> Result<usize> {
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 {
        return Ok(0);
    }
    if ifira > m {
        return Err(Error::IllegalArgument("IFIRA"));
    }
    if ifica + nca > n {
        return Err(Error::IllegalArgument("NCA"));
    }
    if e.nrows() != m || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if q.as_ref().is_some_and(|q| q.nrows() != m || q.ncols() != m) {
        return Err(Error::IllegalArgument("Q"));
    }
    if z.as_ref().is_some_and(|z| z.nrows() != n || z.ncols() != n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if istair.len() < m {
        return Err(Error::IllegalArgument("ISTAIR"));
    }
    let nj = nca;
    let mj = m - ifira;
    // perm[l] = original (0-based, within Aj) index of the column now at l.
    let mut perm: Vec<usize> = (0..nj).collect();
    let mxrank = nj.min(mj);
    let mut rank = mxrank;
    // k: 0-based step index (Fortran K - 1).
    let mut k = 0;
    while k < mxrank {
        let kk = ifira + k;
        let mut bmxnrm = 0.0;
        let mut lsav = k;
        for l in k..nj {
            let ll = ifica + l;
            let bmx = (kk..m).map(|i| a[(i, ll)].abs()).fold(0.0, f64::max);
            if bmx > bmxnrm {
                bmxnrm = bmx;
                lsav = l;
            }
        }
        let ll = ifica + k;
        if bmxnrm < tol {
            a.as_mut().submatrix_mut(kk, ll, m - kk, nj - k).fill(0.0);
            rank = k;
            break;
        }
        if lsav != k {
            for i in 0..m {
                let t = a[(i, ll)];
                a[(i, ll)] = a[(i, ifica + lsav)];
                a[(i, ifica + lsav)] = t;
            }
            perm.swap(k, lsav);
        }
        k += 1;
        // Annihilate A(ii, ll) for ii from m-1 down to ifira+k with rows ii-1, ii.
        for ii in (ifira + k..m).rev() {
            let (mut p, mut r) = (a[(ii - 1, ll)], a[(ii, ll)]);
            let g = drotg(&mut p, &mut r);
            a[(ii - 1, ll)] = p;
            drot_rows(a.as_mut(), ii - 1, ii, ll + 1..n, g.c, g.s);
            a[(ii, ll)] = 0.0;
            if let Some(q) = q.as_mut() {
                drot_cols(q.as_mut(), ii - 1, ii, 0..m, g.c, g.s);
            }
            let (ist1, ist2) = (istair[ii - 1], istair[ii]);
            let itype = if ist1 * ist2 > 0 {
                if ist1 > 0 { 1 } else { 3 }
            } else if ist1 < 0 {
                2
            } else {
                4
            };
            // jp: 0-based column of the boundary pivot (Fortran JPVT - 1).
            let jp = (ist1.unsigned_abs().min(ist2.unsigned_abs())) - 1;
            drot_rows(e.as_mut(), ii - 1, ii, jp..n, g.c, g.s);
            let eijpvt = e[(ii, jp)];
            match itype {
                1 => {
                    let (mut p, mut r) = (e[(ii, jp + 1)], e[(ii, jp)]);
                    let g = drotg(&mut p, &mut r);
                    e[(ii, jp + 1)] = p;
                    drot_cols(e.as_mut(), jp + 1, jp, 0..ii, g.c, g.s);
                    e[(ii, jp)] = 0.0;
                    drot_cols(a.as_mut(), jp + 1, jp, 0..m, g.c, g.s);
                    if let Some(z) = z.as_mut() {
                        drot_cols(z.as_mut(), jp + 1, jp, 0..n, g.c, g.s);
                    }
                }
                2 if eijpvt.abs() < tol => {
                    let istpvt = istair[ii];
                    istair[ii - 1] = istpvt;
                    istair[ii] = -(istpvt + 1);
                    e[(ii, jp)] = 0.0;
                }
                4 if eijpvt.abs() >= tol => {
                    let istpvt = istair[ii - 1];
                    istair[ii - 1] = -istpvt;
                    istair[ii] = istpvt;
                }
                _ => {}
            }
        }
    }
    // DLAPMT backward: column l of Aj goes back to column perm[l], rows 0..ifira+rank.
    let rows = ifira + rank;
    let old = a.as_ref().submatrix(0, ifica, rows, nj).to_owned();
    for (l, &p) in perm.iter().enumerate() {
        a.as_mut().submatrix_mut(0, ifica + p, rows, 1).copy_from(old.as_ref().submatrix(0, l, rows, 1));
    }
    Ok(rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    // E = 0 with every row a non-corner boundary at column ifica+nca+1:
    // the A step alone then must be a QR-like row compression.
    #[test]
    fn row_compression_rank_and_invariance() {
        let (m, n) = (4, 5);
        // Aj = columns 0..3, rank 2 (col 2 = col 0 + col 1).
        let a0 = Mat::from_fn(m, n, |i, j| match j {
            0 => [1.0, 2.0, 0.0, 1.0][i],
            1 => [0.0, 1.0, 3.0, -1.0][i],
            2 => [1.0, 3.0, 3.0, 0.0][i],
            _ => (i + j) as f64,
        });
        let e0 = Mat::<f64>::zeros(m, n);
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut q = Mat::<f64>::identity(m, m);
        let mut z = Mat::<f64>::identity(n, n);
        let mut istair = vec![-4isize; m];
        let rank =
            mb04tt(0, 0, 3, a.as_mut(), e.as_mut(), Some(q.as_mut()), Some(z.as_mut()), &mut istair, 1e-10).unwrap();
        assert_eq!(rank, 2);
        assert_eq!(z, Mat::<f64>::identity(n, n));
        // Rows 2.. of Aj are zero and Q^T A0 equals A (rows 0..2 permuted back).
        for i in 2..m {
            for j in 0..3 {
                assert_eq!(a[(i, j)], 0.0);
            }
        }
        let qa = q.transpose() * &a0;
        assert!((&qa - &a).norm_max() < 1e-12);
        assert!((q.transpose() * &q - Mat::<f64>::identity(m, m)).norm_max() < 1e-14);
    }

    #[test]
    fn echelon_e_is_kept() {
        let (m, n) = (3, 4);
        let a0 = Mat::from_fn(m, n, |i, j| if j == 0 { [1.0, -2.0, 0.5][i] } else { (i * 3 + j) as f64 });
        let e0 = Mat::from_fn(m, n, |i, j| if j > i { (1 + i + j) as f64 } else { 0.0 });
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut q = Mat::<f64>::identity(m, m);
        let mut z = Mat::<f64>::identity(n, n);
        let mut istair = vec![2isize, 3, 4];
        let rank =
            mb04tt(0, 0, 1, a.as_mut(), e.as_mut(), Some(q.as_mut()), Some(z.as_mut()), &mut istair, 1e-10).unwrap();
        assert_eq!(rank, 1);
        assert_eq!((a[(1, 0)], a[(2, 0)]), (0.0, 0.0));
        assert!((q.transpose() * &a0 * &z - &a).norm_max() < 1e-12);
        assert!((q.transpose() * &e0 * &z - &e).norm_max() < 1e-12);
        for i in 0..m {
            let j = istair[i].unsigned_abs() - 1;
            for c in 0..j {
                assert_eq!(e[(i, c)], 0.0);
            }
        }
    }

    #[test]
    fn empty_and_errors() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut e = Mat::<f64>::zeros(2, 2);
        let mut ist = vec![-1isize; 2];
        assert_eq!(mb04tt(0, 0, 3, a.as_mut(), e.as_mut(), None, None, &mut ist, 0.0), Err(Error::IllegalArgument("NCA")));
        let mut a0 = Mat::<f64>::zeros(0, 2);
        let mut e0 = Mat::<f64>::zeros(0, 2);
        assert_eq!(mb04tt(0, 0, 1, a0.as_mut(), e0.as_mut(), None, None, &mut [], 0.0), Ok(0));
    }
}
