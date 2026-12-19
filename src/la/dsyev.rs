//! DSYEV / DSYEVX (JOBZ = 'V', UPLO = 'U'): symmetric eigenvalues and eigenvectors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatRef, Side};

/// Purpose: DSYEV with JOBZ = 'V', UPLO = 'U': eigenvalues of the symmetric
/// matrix whose upper triangle is in `a`, in ascending order, with orthonormal
/// eigenvectors as the columns of the returned matrix.
/// Rationale: faer's self-adjoint eigensolver replaces DSYTRD/DORGTR/DSTEQR.
/// Eigenvector signs (and bases of repeated eigenvalues) may differ from
/// LAPACK; the SLICOT callers (SB10KD, SB10ZD, SG03BU) only use products
/// `V f(D) V'` or basis-invariant updates, so results agree within rounding.
/// Constraints: non-convergence is reported as `Computation { info: 1 }`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsyev(a: MatRef<'_, f64>) -> Result<(Vec<f64>, Mat<f64>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let fail = Error::Computation { info: 1, reason: "symmetric eigenvalue iteration did not converge" };
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let s = Mat::from_fn(n, n, |i, j| if i <= j { a[(i, j)] } else { a[(j, i)] });
    if !s.as_ref().is_all_finite() {
        return Err(fail);
    }
    let evd = s.self_adjoint_eigen(Side::Lower).map_err(|_| fail.clone())?;
    let w: Vec<f64> = (0..n).map(|i| evd.S().column_vector()[i]).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&p, &q| w[p].total_cmp(&w[q]));
    let u = evd.U();
    let v = Mat::from_fn(n, n, |i, j| u[(i, idx[j])]);
    Ok((idx.iter().map(|&k| w[k]).collect(), v))
}

/// Purpose: DSYEVX with JOBZ = 'V', RANGE = 'V', UPLO = 'U': the eigenvalues
/// in the half-open interval `(vl, vu]`, ascending, and their eigenvectors.
/// Rationale: selection from the full [`dsyev`] decomposition; same caveats.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsyevx_range(a: MatRef<'_, f64>, vl: f64, vu: f64) -> Result<(Vec<f64>, Mat<f64>)> {
    if vl >= vu {
        return Err(Error::IllegalArgument("VU"));
    }
    let (w, v) = dsyev(a)?;
    let sel: Vec<usize> = (0..w.len()).filter(|&k| w[k] > vl && w[k] <= vu).collect();
    let z = Mat::from_fn(v.nrows(), sel.len(), |i, j| v[(i, sel[j])]);
    Ok((sel.iter().map(|&k| w[k]).collect(), z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reconstructs_and_sorts() {
        // Only the upper triangle is read.
        let a = mat![[4.0, 1.0, 2.0], [99.0, 3.0, 0.5], [99.0, 99.0, -1.0]];
        let s = mat![[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, -1.0]];
        let (w, v) = dsyev(a.as_ref()).unwrap();
        assert!(w[0] <= w[1] && w[1] <= w[2]);
        let d = Mat::from_fn(3, 3, |i, j| if i == j { w[i] } else { 0.0 });
        let r = &v * &d * v.transpose() - &s;
        assert!(r.norm_max() < 1e-13);
    }

    #[test]
    fn range_selection() {
        let a = mat![[1.0, 0.0], [0.0, 0.25]];
        let (w, z) = dsyevx_range(a.as_ref(), 0.5, 2.0).unwrap();
        assert_eq!(w, vec![1.0]);
        assert!((z[(0, 0)].abs() - 1.0).abs() < 1e-15 && z[(1, 0)] == 0.0);
    }
}
