//! DGEEV with JOBVL = JOBVR = 'N': eigenvalues of a general real matrix (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dgebal::{dgebal, BalanceJob};
use super::dgehrd::dgehrd;
use super::dhseqr::dlahqr;
use crate::error::{Error, Result};
use faer::{Mat, MatRef};

/// Purpose: DGEEV('N','N'): eigenvalues `(wr, wi)` of the square `a`, complex
/// pairs adjacent with positive imaginary part first.
/// Rationale: Same steps as reference LAPACK: DGEBAL('B'), DGEHRD, DHSEQR('E','N')
/// (DLAHQR on ILO..IHI, diagonal entries outside it).
/// Assumptions: DGEEV's scaling of matrices with norm near under/overflow is omitted.
/// Constraints: `Error::Computation{info}` when the QR iteration fails (Fortran INFO > 0).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgeev_eig(a: MatRef<'_, f64>) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    if n == 0 {
        return Ok((wr, wi));
    }
    let mut h = a.to_owned();
    let bal = dgebal(BalanceJob::Both, h.as_mut())?;
    let _ = dgehrd(bal.ilo, bal.ihi, h.as_mut());
    for j in 0..n {
        for i in j + 2..n {
            h[(i, j)] = 0.0;
        }
    }
    for i in (0..bal.ilo).chain(bal.ihi..n) {
        wr[i] = h[(i, i)];
    }
    if bal.ihi > bal.ilo + 1 {
        let mut z = Mat::<f64>::zeros(0, 0);
        let info = dlahqr(false, false, h.as_mut(), bal.ilo + 1, bal.ihi, &mut wr, &mut wi, z.as_mut());
        if info != 0 {
            return Err(Error::Computation { info: info as i32, reason: "the QR algorithm failed" });
        }
    } else if bal.ihi == bal.ilo + 1 {
        wr[bal.ilo] = h[(bal.ilo, bal.ilo)];
    }
    Ok((wr, wi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_and_complex_eigenvalues() {
        // Block diag of [[0,-2],[2,0]] (eigs +-2i) and 3, mixed by a permutation.
        let a = faer::mat![[3.0, 1.0, 0.0], [0.0, 0.0, -2.0], [0.0, 2.0, 0.0]];
        let (wr, wi) = dgeev_eig(a.as_ref()).unwrap();
        let mut im: Vec<f64> = wi.clone();
        im.sort_by(f64::total_cmp);
        assert!((im[0] + 2.0).abs() < 1e-12 && im[1].abs() < 1e-12 && (im[2] - 2.0).abs() < 1e-12);
        assert!(wr.iter().any(|&x| (x - 3.0).abs() < 1e-12));
        let a = faer::mat![[4.0, 1.0, 2.0], [1.0, 3.0, 0.0], [2.0, 0.0, 5.0]];
        let (wr, _) = dgeev_eig(a.as_ref()).unwrap();
        assert!((wr.iter().sum::<f64>() - 12.0).abs() < 1e-12);
    }
}
