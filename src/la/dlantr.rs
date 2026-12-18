//! DLANTR: norm of a trapezoidal or triangular matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlange::{norm_of, Norm};
use crate::types::{Diag, Uplo};
use faer::MatRef;

/// DLANTR: the `norm` of the `uplo` trapezoid of `a`; with `Diag::Unit` the
/// diagonal is taken as ones and not referenced.
pub fn dlantr(norm: Norm, uplo: Uplo, diag: Diag, a: MatRef<'_, f64>) -> f64 {
    let inc = |i: usize, j: usize| if uplo == Uplo::Upper { i <= j } else { i >= j };
    norm_of(norm, a, inc, diag == Diag::Unit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn triangle_norms() {
        let a = mat![[1.0, -2.0], [9.0, 4.0]];
        assert_eq!(dlantr(Norm::One, Uplo::Upper, Diag::NonUnit, a.as_ref()), 6.0);
        assert_eq!(dlantr(Norm::Inf, Uplo::Lower, Diag::NonUnit, a.as_ref()), 13.0);
        assert_eq!(dlantr(Norm::Max, Uplo::Upper, Diag::Unit, a.as_ref()), 2.0);
    }
}
