//! DGETRI: inverse of a matrix from its DGETRF LU factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dgetrs::dgetrs;
use crate::types::Trans;
use faer::{Mat, MatMut};

/// DGETRI: overwrite the DGETRF factors in `a` with `inv(A)`. Returns
/// `Some(i)` (1-based, LAPACK INFO) and leaves `a` unchanged when `U(i,i)` is 0.
/// Rationale: solving against the identity gives the inverse to rounding
/// accuracy; the result form does not depend on LAPACK's in-place order.
pub fn dgetri(mut a: MatMut<'_, f64>, ipiv: &[usize]) -> Option<usize> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    if let Some(i) = (0..n).find(|&i| a[(i, i)] == 0.0) {
        return Some(i + 1);
    }
    let mut x = Mat::<f64>::identity(n, n);
    dgetrs(Trans::No, a.as_ref(), ipiv, x.as_mut());
    a.copy_from(&x);
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn inverse() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut b = a.clone();
        let (ipiv, _) = dgetrf(b.as_mut());
        assert_eq!(dgetri(b.as_mut(), &ipiv), None);
        let e = mat![[-2.0, 1.0], [1.5, -0.5]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((b[(i, j)] - e[(i, j)]).abs() < 1e-14);
            }
        }
    }
}
