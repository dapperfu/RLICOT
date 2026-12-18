//! DGETRI: inverse of a matrix from its LU factorization.
//! The inverse is obtained by solving `A X = I` with DGETRS; the result
//! agrees with the reference routine to rounding.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dgetrs::dgetrs;
use crate::types::Trans;
use faer::{Mat, MatMut};

/// DGETRI: overwrite `lu` (from `dgetrf`) by `A^{-1}`. Returns the 1-based
/// index of a zero diagonal entry of `U` (INFO > 0, `lu` unchanged) if any.
pub fn dgetri(mut lu: MatMut<'_, f64>, ipiv: &[usize]) -> Option<usize> {
    let n = lu.nrows();
    if let Some(i) = (0..n).find(|&i| lu[(i, i)] == 0.0) {
        return Some(i + 1);
    }
    let mut x = Mat::<f64>::identity(n, n);
    dgetrs(Trans::No, lu.as_ref(), ipiv, x.as_mut());
    lu.copy_from(&x);
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn inverse() {
        let a = mat![[1.0, 2.0], [4.0, 3.0]];
        let mut lu = a.clone();
        let (p, _) = dgetrf(lu.as_mut());
        assert_eq!(dgetri(lu.as_mut(), &p), None);
        assert!((&a * &lu - Mat::<f64>::identity(2, 2)).norm_max() < 1e-15);
    }
}
