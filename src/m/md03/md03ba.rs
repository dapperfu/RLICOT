//! MD03BA: QRFACT callback of MD03BD for a full Jacobian; a thin wrapper of
//! MD03BX (SSS-MD03BA).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::Result;
use crate::m::md03::md03bx::{md03bx, Md03bxOut};
use faer::{ColMut, MatRef};

/// Purpose: Compute the pivoted QR factorization of the m-by-n Jacobian `j`,
/// overwrite `e` by `Q' * e`, and return R, pivots, column norms of J and the
/// scaled gradient norm. The Fortran IPAR(1) = M is the row count of `j`.
/// Reference: Req: SSS-MD03BA, plans/20261218_173616_complete-slicot-port.md
pub fn md03ba(fnorm: f64, j: MatRef<'_, f64>, e: ColMut<'_, f64>) -> Result<Md03bxOut> {
    md03bx(fnorm, j, e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use faer::{col, mat};

    #[test]
    fn matches_md03bx() {
        let j = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let mut e1 = col![1.0, -1.0, 2.0];
        let mut e2 = e1.clone();
        let fnorm = e1.norm_l2();
        let a = md03ba(fnorm, j.as_ref(), e1.as_mut()).unwrap();
        let b = md03bx(fnorm, j.as_ref(), e2.as_mut()).unwrap();
        assert_eq!(a, b);
        assert_eq!(e1, e2);
        assert!((a.jnorms[1] - 69f64.sqrt()).abs() < 1e-13);
    }

    #[test]
    fn rejects_m_lt_n() {
        let j = mat![[1.0, 2.0]];
        let mut e = col![1.0];
        assert!(matches!(md03ba(1.0, j.as_ref(), e.as_mut()), Err(Error::IllegalArgument(_))));
    }
}
