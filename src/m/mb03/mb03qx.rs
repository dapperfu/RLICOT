//! MB03QX: eigenvalues of an upper quasi-triangular matrix (SSS-MB03QX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlanv2::dlanv2;
use faer::MatRef;

/// Purpose: eigenvalues of a real Schur form, in diagonal order.
/// Reference: Req: SSS-MB03QX, plans/20261218_173616_complete-slicot-port.md
///
/// Returns `(wr, wi)`. For a 2-by-2 block with complex eigenvalues,
/// `wi[i] > 0` and `wi[i+1] = -wi[i]`. Elements below the subdiagonal are
/// not referenced.
pub fn mb03qx(t: MatRef<'_, f64>) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = t.nrows();
    if t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    let mut wr = vec![0.0; n];
    let mut wi = vec![0.0; n];
    let mut i = 0;
    while i < n {
        if i + 1 < n && t[(i + 1, i)] != 0.0 {
            let r = dlanv2(t[(i, i)], t[(i, i + 1)], t[(i + 1, i)], t[(i + 1, i + 1)]);
            wr[i] = r.rt1r;
            wi[i] = r.rt1i;
            wr[i + 1] = r.rt2r;
            wi[i + 1] = r.rt2i;
            i += 2;
        } else {
            wr[i] = t[(i, i)];
            i += 1;
        }
    }
    Ok((wr, wi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn blocks() {
        let t = mat![[2.0, 1.0, 5.0], [0.0, 1.0, -2.0], [0.0, 3.0, 1.0]];
        let (wr, wi) = mb03qx(t.as_ref()).unwrap();
        assert_eq!(wr[0], 2.0);
        assert!((wr[1] - 1.0).abs() < 1e-14 && (wr[2] - 1.0).abs() < 1e-14);
        assert!((wi[1] - 6f64.sqrt()).abs() < 1e-14 && wi[2] == -wi[1]);
        assert!(mb03qx(faer::Mat::<f64>::zeros(2, 3).as_ref()).is_err());
    }
}
