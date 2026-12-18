//! DGETRI: inverse of a matrix from its DGETRF factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dgetrs::dgetrs;
use crate::types::Trans;
use faer::{Mat, MatMut};

/// DGETRI: overwrite the LU factors `lu` (with pivots `ipiv`) of square `A`
/// with `inv(A)`. Returns INFO: 0, or the 1-based index of a zero pivot (then
/// `lu` is left unchanged).
pub fn dgetri(mut lu: MatMut<'_, f64>, ipiv: &[usize]) -> usize {
    let n = lu.nrows();
    if let Some(i) = (0..n).find(|&i| lu[(i, i)] == 0.0) {
        return i + 1;
    }
    let mut x = Mat::<f64>::identity(n, n);
    dgetrs(Trans::No, lu.as_ref(), ipiv, x.as_mut());
    lu.copy_from(&x);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn inverts() {
        let a = mat![[0.0, 2.0], [4.0, 1.0]];
        let mut lu = a.clone();
        let (ipiv, _) = dgetrf(lu.as_mut());
        assert_eq!(dgetri(lu.as_mut(), &ipiv), 0);
        let p = &a * &lu;
        assert!((p[(0, 0)] - 1.0).abs() < 1e-15 && p[(0, 1)].abs() < 1e-15 && (p[(1, 1)] - 1.0).abs() < 1e-15);
    }
}
