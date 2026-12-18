//! MB01XD: `U^T U` or `L L^T` overwriting the triangular factor (SSS-MB01XD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01xy::mb01xy;
use crate::error::Result;
use crate::types::Uplo;
use faer::MatMut;

/// MB01XD: blocked Fortran form of [`mb01xy`]. Here faer does the blocking,
/// so it computes the same result through MB01XY.
pub fn mb01xd(uplo: Uplo, a: MatMut<'_, f64>) -> Result<()> {
    mb01xy(uplo, a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn gram() {
        let mut a = mat![[2.0, 1.0], [5.0, 3.0]];
        mb01xd(Uplo::Upper, a.as_mut()).unwrap();
        assert_eq!(a, mat![[4.0, 2.0], [5.0, 10.0]]);
    }
}
