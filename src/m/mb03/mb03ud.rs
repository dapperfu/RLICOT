//! MB03UD: singular value decomposition of an upper triangular matrix
//! (SSS-MB03UD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatMut};

/// Purpose: `A = Q*S*P'` for upper triangular A, with descending singular
/// values; optional Q and P'.
/// Rationale: singular vectors are only defined up to a common sign per
/// singular pair, so faer's SVD gives the documented result (SRS-003) in place
/// of the Fortran DGEBRD/DBDSQR sequence.
/// Reference: Req: SSS-MB03UD, plans/20261218_173616_complete-slicot-port.md
///
/// The strictly lower triangle of `a` is not referenced on entry and is set
/// to zero. On exit, if `wantp`, `a` holds `P'`; otherwise `a` keeps its
/// upper triangle. Returns `(sv, q)` with `q = Some(Q)` when `wantq`.
/// A convergence failure is `Error::Computation` with INFO = 1.
pub fn mb03ud(wantq: bool, wantp: bool, mut a: MatMut<'_, f64>) -> Result<(Vec<f64>, Option<Mat<f64>>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    for j in 0..n {
        for i in j + 1..n {
            a[(i, j)] = 0.0;
        }
    }
    if n == 0 {
        return Ok((Vec::new(), if wantq { Some(Mat::zeros(0, 0)) } else { None }));
    }
    let fail = || Error::Computation { info: 1, reason: "the SVD iteration failed to converge" };
    if !wantq && !wantp {
        let sv = a.as_ref().singular_values().map_err(|_| fail())?;
        return Ok((sv, None));
    }
    let svd = a.as_ref().svd().map_err(|_| fail())?;
    let sv: Vec<f64> = (0..n).map(|i| svd.S()[i]).collect();
    if wantp {
        let v = svd.V();
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = v[(j, i)];
            }
        }
    }
    let q = if wantq { Some(svd.U().to_owned()) } else { None };
    Ok((sv, q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reconstructs() {
        let a0 = mat![[3.0, 1.0, -2.0], [9.0, 2.0, 4.0], [9.0, 9.0, -1.0]];
        let mut a = a0.clone();
        let (sv, q) = mb03ud(true, true, a.as_mut()).unwrap();
        assert!(sv[0] >= sv[1] && sv[1] >= sv[2] && sv[2] >= 0.0);
        let q = q.unwrap();
        let mut s = Mat::<f64>::zeros(3, 3);
        for i in 0..3 {
            s[(i, i)] = sv[i];
        }
        let r: Mat<f64> = &q * &s * &a;
        for i in 0..3 {
            for j in 0..3 {
                let e = if i <= j { a0[(i, j)] } else { 0.0 };
                assert!((r[(i, j)] - e).abs() < 1e-13);
            }
        }
        let mut b = a0.clone();
        let (sv2, q2) = mb03ud(false, false, b.as_mut()).unwrap();
        assert!(q2.is_none() && (sv2[0] - sv[0]).abs() < 1e-13);
        assert_eq!(b[(1, 0)], 0.0);
        assert_eq!(b[(0, 1)], 1.0);
    }
}
