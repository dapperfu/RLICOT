//! MB01SD: row and/or column scaling of a general matrix (SSS-MB01SD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use faer::MatMut;

/// Which scaling MB01SD applies (Fortran JOBS = 'C', 'R', 'B', other).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleJob {
    /// `a = a * diag(c)`.
    Columns,
    /// `a = diag(r) * a`.
    Rows,
    /// `a = diag(r) * a * diag(c)`.
    Both,
    /// Leave `a` unchanged.
    None,
}

/// MB01SD: scale `a` (m x n) by row factors `r` (length m) and/or column
/// factors `c` (length n). Unused factor slices may be empty.
pub fn mb01sd(job: ScaleJob, mut a: MatMut<'_, f64>, r: &[f64], c: &[f64]) -> Result<()> {
    let (m, n) = (a.nrows(), a.ncols());
    let rows = matches!(job, ScaleJob::Rows | ScaleJob::Both);
    let cols = matches!(job, ScaleJob::Columns | ScaleJob::Both);
    if rows && r.len() < m {
        return Err(Error::IllegalArgument("R"));
    }
    if cols && c.len() < n {
        return Err(Error::IllegalArgument("C"));
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    // Job match hoisted out of the element loop; each branch is a slice loop.
    for j in 0..n {
        let cj = if cols { c[j] } else { 1.0 };
        crate::la::simd::with_mat_col(a.as_mut(), j, |x| match job {
            ScaleJob::Columns => crate::la::simd::scal(cj, x),
            ScaleJob::Rows => {
                for (xi, ri) in x.iter_mut().zip(r) {
                    *xi = ri * *xi;
                }
            }
            ScaleJob::Both => {
                for (xi, ri) in x.iter_mut().zip(r) {
                    *xi = cj * ri * *xi;
                }
            }
            ScaleJob::None => {}
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scaling() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut b = a.clone();
        mb01sd(ScaleJob::Both, b.as_mut(), &[2.0, 3.0], &[10.0, 100.0]).unwrap();
        assert_eq!(b, mat![[20.0, 400.0], [90.0, 1200.0]]);
        let mut b = a.clone();
        mb01sd(ScaleJob::Rows, b.as_mut(), &[2.0, 3.0], &[]).unwrap();
        assert_eq!(b, mat![[2.0, 4.0], [9.0, 12.0]]);
        assert!(mb01sd(ScaleJob::Columns, b.as_mut(), &[], &[1.0]).is_err());
    }
}
