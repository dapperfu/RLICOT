//! DLANSY: norms of a symmetric matrix stored in one triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlange::{norm_of, Norm};
use crate::types::Uplo;
use faer::MatRef;

/// DLANSY: `norm` of the symmetric matrix whose `uplo` triangle is in square `a`
/// (the other triangle is not referenced).
pub fn dlansy(norm: Norm, uplo: Uplo, a: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    let up = uplo == Uplo::Upper;
    norm_of(norm, n, n, |i, j| {
        let (lo, hi) = (i.min(j), i.max(j));
        if up { a[(lo, hi)] } else { a[(hi, lo)] }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reads_one_triangle() {
        let a = mat![[1.0, -2.0], [99.0, 4.0]];
        assert_eq!(dlansy(Norm::One, Uplo::Upper, a.as_ref()), 6.0);
        assert_eq!(dlansy(Norm::One, Uplo::Lower, a.as_ref()), 103.0);
    }
}
