//! MB01UW: in-place `A := alpha*op(H)*A` or `A := alpha*A*op(H)` with upper Hessenberg `H` (SSS-MB01UW).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01ud::mb01ud;
use crate::error::Result;
use crate::types::{Side, Trans};
use faer::{MatMut, MatRef};

/// MB01UW: in-place form of [`mb01ud`]. `alpha == 0` sets `a` to zero without reading it.
pub fn mb01uw(side: Side, trans: Trans, alpha: f64, h: MatRef<'_, f64>, mut a: MatMut<'_, f64>) -> Result<()> {
    let a0 = a.to_owned();
    mb01ud(side, trans, alpha, h, a0.as_ref(), a.as_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn in_place() {
        let h = mat![[1.0, 2.0], [3.0, 4.0]];
        let a0 = mat![[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]];
        let mut a = a0.clone();
        mb01uw(Side::Left, Trans::No, 1.0, h.as_ref(), a.as_mut()).unwrap();
        let exp: Mat<f64> = &h * &a0;
        assert_eq!(a, exp);
        let mut a = mat![[f64::NAN]];
        mb01uw(Side::Left, Trans::No, 0.0, mat![[1.0]].as_ref(), a.as_mut()).unwrap();
        assert_eq!(a[(0, 0)], 0.0);
    }
}
