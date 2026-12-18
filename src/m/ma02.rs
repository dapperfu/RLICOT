//! MA02: matrix manipulation utilities (transpose, reverse, pack, swap).
//! Indices are 0-based. Reference: plans/20261218_165926_crate-setup-aux-and-ma-routines.md

use crate::error::{Error, Result};
use faer::{MatMut, MatRef};

/// Which part of a matrix a routine acts on (Fortran JOB/UPLO = 'U', 'L', other).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Upper,
    Lower,
    Full,
}

/// Triangle of a symmetric matrix (Fortran UPLO = 'U' or 'L').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Uplo {
    Upper,
    Lower,
}

/// MA02AD: store the transpose of `a` (or of its upper/lower trapezoid) into `b` (SSS-MA02AD).
pub fn ma02ad(job: Part, a: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.nrows() < n || b.ncols() < m {
        return Err(Error::IllegalArgument("B"));
    }
    for j in 0..n {
        let rows = match job {
            Part::Upper => 0..(j + 1).min(m),
            Part::Lower => j.min(m)..m,
            Part::Full => 0..m,
        };
        for i in rows {
            b[(j, i)] = a[(i, j)];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests_ma02ad {
    use super::*;
    use faer::Mat;

    #[test]
    fn transpose_parts() {
        let a = Mat::from_fn(2, 3, |i, j| (10 * i + j + 1) as f64);
        let mut b = Mat::<f64>::zeros(3, 2);
        ma02ad(Part::Full, a.as_ref(), b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 2, |i, j| a[(j, i)]));
        let mut b = Mat::<f64>::zeros(3, 2);
        ma02ad(Part::Upper, a.as_ref(), b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 2, |i, j| if j <= i { a[(j, i)] } else { 0.0 }));
        let mut b = Mat::<f64>::zeros(3, 2);
        ma02ad(Part::Lower, a.as_ref(), b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 2, |i, j| if j >= i { a[(j, i)] } else { 0.0 }));
        assert!(ma02ad(Part::Full, a.as_ref(), Mat::<f64>::zeros(2, 2).as_mut()).is_err());
    }
}
