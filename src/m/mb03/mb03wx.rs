//! MB03WX: eigenvalues of a product of quasi-triangular and triangular
//! matrices (SSS-MB03WX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlanv2::dlanv2;
use faer::MatRef;

/// Purpose: eigenvalues of `T_1*T_2*...*T_p` from a periodic Schur form.
/// Reference: Req: SSS-MB03WX, plans/20261218_173616_complete-slicot-port.md
///
/// `t[0]` is upper quasi-triangular, `t[1..]` upper triangular, all N-by-N.
/// Returns `(wr, wi)` in the diagonal order of `T_1`; complex pairs have
/// `wi[i] > 0`, `wi[i+1] = -wi[i]`. Entries below the (sub)diagonal are not
/// referenced.
pub fn mb03wx(t: &[MatRef<'_, f64>]) -> Result<(Vec<f64>, Vec<f64>)> {
    if t.is_empty() {
        return Err(Error::IllegalArgument("P"));
    }
    let n = t[0].nrows();
    if t.iter().any(|m| m.nrows() != n || m.ncols() != n) {
        return Err(Error::IllegalArgument("T"));
    }
    let t1 = t[0];
    let mut wr = vec![0.0; n];
    let mut wi = vec![0.0; n];
    let mut i = 0;
    while i < n {
        if i + 1 < n && t1[(i + 1, i)] != 0.0 {
            let i1 = i + 1;
            let (mut t11, mut t12, mut t22) = (1.0, 0.0, 1.0);
            for tj in &t[1..] {
                t22 *= tj[(i1, i1)];
                t12 = t11 * tj[(i, i1)] + t12 * tj[(i1, i1)];
                t11 *= tj[(i, i)];
            }
            let a11 = t1[(i, i)] * t11;
            let a12 = t1[(i, i)] * t12 + t1[(i, i1)] * t22;
            let a21 = t1[(i1, i)] * t11;
            let a22 = t1[(i1, i)] * t12 + t1[(i1, i1)] * t22;
            let r = dlanv2(a11, a12, a21, a22);
            wr[i] = r.rt1r;
            wi[i] = r.rt1i;
            wr[i1] = r.rt2r;
            wi[i1] = r.rt2i;
            i += 2;
        } else {
            wr[i] = t.iter().map(|tj| tj[(i, i)]).product();
            i += 1;
        }
    }
    Ok((wr, wi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn product_eigenvalues() {
        let t1 = mat![[1.0, -2.0, 1.0], [3.0, 1.0, 4.0], [0.0, 0.0, 2.0]];
        let t2 = mat![[2.0, 1.0, 3.0], [0.0, 0.5, 1.0], [0.0, 0.0, 3.0]];
        let (wr, wi) = mb03wx(&[t1.as_ref(), t2.as_ref()]).unwrap();
        assert_eq!(wr[2], 6.0);
        let p: Mat<f64> = &t1 * &t2;
        let tr = p[(0, 0)] + p[(1, 1)];
        let det = p[(0, 0)] * p[(1, 1)] - p[(0, 1)] * p[(1, 0)];
        assert!((wr[0] + wr[1] - tr).abs() < 1e-13);
        assert!((wr[0] * wr[1] - wi[0] * wi[1] - det).abs() < 1e-12);
        assert!(wi[1] == -wi[0]);
        assert!(mb03wx(&[]).is_err());
    }
}
