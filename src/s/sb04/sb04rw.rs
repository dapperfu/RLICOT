//! SB04RW: right-hand side for a Hessenberg system with one offdiagonal (SSS-SB04RW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb04rv::{rhs_shapes, rhs_vectors, Sb04rvAbSchr};
use crate::error::Result;
use crate::types::Uplo;
use faer::MatRef;

/// SB04RW: construct the right-hand side `D` of a system with one
/// right-hand side for the Sylvester equation `X + A X B = C`. `c`
/// (`n x m`) holds the untouched part of `C` and the solution computed so
/// far; `indx` (0-based) is the column (`Sb04rvAbSchr::B`) or row (`Sb04rvAbSchr::A`)
/// of `C` used, and `uplo` tells whether `ab` is upper or lower Hessenberg.
///
/// Returns `D` of length `n` (`Sb04rvAbSchr::B`) or `m` (`Sb04rvAbSchr::A`). For
/// `n == 0` or `m == 0` the result is all zero (Fortran leaves D unset).
pub fn sb04rw(
    abschr: Sb04rvAbSchr,
    uplo: Uplo,
    c: MatRef<'_, f64>,
    indx: usize,
    ab: MatRef<'_, f64>,
    ba: MatRef<'_, f64>,
) -> Result<Vec<f64>> {
    rhs_shapes(abschr, c, ab, ba, 1, indx)?;
    Ok(rhs_vectors(abschr, uplo, c, indx, 1, ab, ba))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn column_and_row() {
        let c = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let a = mat![[1.0, -1.0], [2.0, 0.5]];
        let b = mat![[1.0, 2.0, 0.0], [3.0, 1.0, 1.0], [0.5, 2.0, 4.0]];
        // B, upper, column 2: D = C(:,2) - A * C(:,0..2) * B(0..2,2).
        let d = sb04rw(Sb04rvAbSchr::B, Uplo::Upper, c.as_ref(), 2, b.as_ref(), a.as_ref()).unwrap();
        let w = c.as_ref().subcols(0, 2) * b.as_ref().submatrix(0, 2, 2, 1);
        let e = c.as_ref().subcols(2, 1) - &a * &w;
        assert_eq!(d, vec![e[(0, 0)], e[(1, 0)]]);
        // B, lower, column 0: uses columns 1..3 and B(1..3,0).
        let d = sb04rw(Sb04rvAbSchr::B, Uplo::Lower, c.as_ref(), 0, b.as_ref(), a.as_ref()).unwrap();
        let w = c.as_ref().subcols(1, 2) * b.as_ref().submatrix(1, 0, 2, 1);
        let e = c.as_ref().subcols(0, 1) - &a * &w;
        assert_eq!(d, vec![e[(0, 0)], e[(1, 0)]]);
        // A, upper, row 0: D = C(0,:) - (A(0,1) * C(1,:)) * B.
        let d = sb04rw(Sb04rvAbSchr::A, Uplo::Upper, c.as_ref(), 0, a.as_ref(), b.as_ref()).unwrap();
        let w = c.as_ref().subrows(1, 1) * faer::Scale(a[(0, 1)]);
        let e = c.as_ref().subrows(0, 1) - &w * &b;
        assert_eq!(d, (0..3).map(|j| e[(0, j)]).collect::<Vec<_>>());
        // A, lower, row 0 and A, upper, last row: no coupling, D = C row.
        let d = sb04rw(Sb04rvAbSchr::A, Uplo::Lower, c.as_ref(), 0, a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(d, vec![1.0, 2.0, 3.0]);
        let z = Mat::<f64>::zeros(0, 3);
        let a0 = Mat::<f64>::zeros(0, 0);
        assert_eq!(sb04rw(Sb04rvAbSchr::A, Uplo::Upper, z.as_ref(), 0, a0.as_ref(), b.as_ref()).unwrap(), vec![0.0; 3]);
    }
}
