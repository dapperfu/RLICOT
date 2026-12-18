//! MB04TV: column-compress the rows of a submatrix of A by Givens rotations,
//! updating E and optionally Z (SSS-MB04TV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::drot::drot_cols;
use crate::la::drotg::drotg;
use faer::MatMut;

/// MB04TV: reduce the `nra x nca` submatrix `A(ifira.., ifica..)` (0-based
/// starts) to upper triangular form with its zeros on the left, using
/// column Givens rotations applied from the last row upwards. The rotations
/// are applied to rows `0..ifira` of `e` and, when given, to the n x n `z`.
/// `n = a.ncols()`; `a` and `e` share the column count, `e` needs `ifira` rows.
/// Row `i` of the submatrix is annihilated in all columns left of column
/// `ifica + nca - nra + (i - ifira)`, so `nca >= nra` is the meaningful case.
pub fn mb04tv(
    nra: usize,
    nca: usize,
    ifira: usize,
    ifica: usize,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut z: Option<MatMut<'_, f64>>,
) -> Result<()> {
    let n = a.ncols();
    if n == 0 || nra == 0 || nca == 0 {
        return Ok(());
    }
    if ifira + nra > a.nrows() {
        return Err(Error::IllegalArgument("NRA"));
    }
    if ifica + nca > n || nra > nca {
        return Err(Error::IllegalArgument("NCA"));
    }
    if e.ncols() != n || e.nrows() < ifira {
        return Err(Error::IllegalArgument("E"));
    }
    if let Some(z) = &z {
        if z.nrows() != n || z.ncols() != n {
            return Err(Error::IllegalArgument("Z"));
        }
    }
    let mut jpvt = ifica + nca;
    for i in (ifira..ifira + nra).rev() {
        jpvt -= 1;
        for j in (ifica..jpvt).rev() {
            let (mut p, mut q) = (a[(i, jpvt)], a[(i, j)]);
            let g = drotg(&mut p, &mut q);
            a[(i, jpvt)] = p;
            drot_cols(a.as_mut(), jpvt, j, 0..i, g.c, g.s);
            a[(i, j)] = 0.0;
            drot_cols(e.as_mut(), jpvt, j, 0..ifira, g.c, g.s);
            if let Some(z) = z.as_mut() {
                drot_cols(z.as_mut(), jpvt, j, 0..n, g.c, g.s);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn compresses_and_preserves_products() {
        let (m, n) = (4, 5);
        let a0 = Mat::from_fn(m, n, |i, j| ((i * 5 + j * 3) % 7) as f64 - 3.0);
        let e0 = Mat::from_fn(m, n, |i, j| ((i * 2 + j * 5) % 9) as f64 - 4.0);
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut z = Mat::<f64>::identity(n, n);
        mb04tv(2, 3, 1, 1, a.as_mut(), e.as_mut(), Some(z.as_mut())).unwrap();
        // Row 2 zero in columns 1..3, row 1 zero in column 1.
        assert_eq!((a[(2, 1)], a[(2, 2)], a[(1, 1)]), (0.0, 0.0, 0.0));
        // Rows 0..=1 of A and row 0 of E equal the input times Z; Z orthogonal.
        let az = &a0 * &z;
        for i in 0..2 {
            for j in 0..n {
                assert!((az[(i, j)] - a[(i, j)]).abs() < 1e-12);
            }
        }
        let ez = &e0 * &z;
        for j in 0..n {
            assert!((ez[(0, j)] - e[(0, j)]).abs() < 1e-12);
        }
        assert!((z.transpose() * &z - Mat::<f64>::identity(n, n)).norm_max() < 1e-14);
        // Row 2 of A: only touched in its own entries; norm kept.
        let r0: f64 = (1..4).map(|j| a0[(2, j)].powi(2)).sum::<f64>().sqrt();
        assert!((a[(2, 3)].abs() - r0).abs() < 1e-12);
    }
}
