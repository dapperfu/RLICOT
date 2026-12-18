//! LAPACK DLANSY: norm of a symmetric matrix stored in one triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::MatRef;

/// Norm selector of DLANSY (`'M'`, `'1'`/`'O'`, `'I'`, `'F'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    Max,
    One,
    Inf,
    Frobenius,
}

/// DLANSY: norm of the symmetric matrix whose `uplo` triangle is in `a`.
/// The other triangle is not referenced. One and infinity norms coincide.
pub fn dlansy(norm: Norm, uplo: Uplo, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    let el = |i: usize, j: usize| {
        let (i, j) = if (uplo == Uplo::Upper) == (i <= j) { (i, j) } else { (j, i) };
        a[(i, j)]
    };
    let all = || (0..n).flat_map(move |j| (0..n).map(move |i| (i, j)));
    match norm {
        Norm::Max => all().map(|(i, j)| el(i, j).abs()).fold(0.0, f64::max),
        Norm::One | Norm::Inf => (0..n).map(|j| (0..n).map(|i| el(i, j).abs()).sum::<f64>()).fold(0.0, f64::max),
        Norm::Frobenius => all().map(|(i, j)| el(i, j).powi(2)).sum::<f64>().sqrt(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn norms_from_one_triangle() {
        let a = mat![[1.0, -2.0], [99.0, 3.0]];
        assert_eq!(dlansy(Norm::One, Uplo::Upper, a.as_ref()), 5.0);
        assert_eq!(dlansy(Norm::Max, Uplo::Upper, a.as_ref()), 3.0);
        assert_eq!(dlansy(Norm::Frobenius, Uplo::Upper, a.as_ref()), 18f64.sqrt());
        assert_eq!(dlansy(Norm::Inf, Uplo::Lower, a.as_ref()), 102.0);
    }
}
