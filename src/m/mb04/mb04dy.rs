//! MB04DY: symplectic or norm scaling of a Hamiltonian matrix (SSS-MB04DY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlascl, PRECISION, SAFE_MIN};
use crate::la::dgebal::dgebal_scale;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::types::{Part, Uplo};
use faer::MatMut;

/// Scaling strategy of MB04DY (JOBSCL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mb04dyJob {
    /// 'S': symplectic scaling `H' = diag(D, D^-1)^-1 H diag(D, D^-1)`.
    Symplectic,
    /// '1' or 'O': norm scaling by `tau`.
    Norm,
    /// 'N': do nothing.
    None,
}

/// MB04DY: scale the Hamiltonian `H = [A G; Q -A^T]`. `qg` is N-by-(N+1):
/// lower triangle of Q in columns 0..N, upper triangle of G in columns 1..N+1.
/// Returns D (length N) for `Symplectic`, `[tau]` for `Norm`, empty for `None`
/// (then `a` and `qg` are not referenced).
/// Purpose: balance a Hamiltonian matrix before eigenvalue computation.
/// Reference: Req: SSS-MB04DY, plans/20261218_173616_complete-slicot-port.md
pub fn mb04dy(job: Mb04dyJob, mut a: MatMut<'_, f64>, mut qg: MatMut<'_, f64>) -> Result<Vec<f64>> {
    let n = a.nrows();
    if job == Mb04dyJob::None {
        return Ok(Vec::new());
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if qg.nrows() != n || qg.ncols() != n + 1 {
        return Err(Error::IllegalArgument("QG"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let base = 2.0f64;
    let sfmax = (PRECISION / base) / SAFE_MIN;
    let sfmin = 1.0 / sfmax;
    if job == Mb04dyJob::Norm {
        let anrm = dlange(Norm::One, a.as_ref());
        let gnrm = dlansy(Norm::One, Uplo::Upper, qg.as_ref().subcols(1, n));
        let qnrm = dlansy(Norm::One, Uplo::Lower, qg.as_ref().subcols(0, n));
        let y = 1.0f64.max(anrm).max(gnrm).max(qnrm);
        let mut tau = 1.0f64;
        while tau < y && tau < sfmax.sqrt() {
            tau *= base;
        }
        if tau > 1.0 {
            if (tau / base - y).abs() < (tau - y).abs() {
                tau /= base;
            }
            dlascl(Part::Full, tau, 1.0, a.as_mut())?;
            dlascl(Part::Upper, tau, 1.0, qg.as_mut().subcols_mut(1, n))?;
            dlascl(Part::Upper, tau, 1.0, qg.as_mut().subcols_mut(1, n))?;
        }
        return Ok(vec![tau]);
    }
    let mut d = dgebal_scale(a.as_mut())?;
    for j in 0..n {
        for i in j..n {
            qg[(i, j)] = qg[(i, j)] * d[j] * d[i];
        }
    }
    for j in 1..=n {
        for i in 0..j {
            qg[(i, j)] = qg[(i, j)] / d[j - 1] / d[i];
        }
    }
    let gnrm = dlansy(Norm::One, Uplo::Upper, qg.as_ref().subcols(1, n));
    let qnrm = dlansy(Norm::One, Uplo::Lower, qg.as_ref().subcols(0, n));
    let rho = if gnrm == 0.0 {
        if qnrm == 0.0 { 1.0 } else { sfmax }
    } else if qnrm == 0.0 {
        sfmin
    } else {
        qnrm.sqrt() / gnrm.sqrt()
    };
    dlascl(Part::Lower, rho, 1.0, qg.as_mut().subcols_mut(0, n))?;
    dlascl(Part::Upper, 1.0, rho, qg.as_mut().subcols_mut(1, n))?;
    let sr = rho.sqrt();
    for v in d.iter_mut() {
        *v /= sr;
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn norm_scaling() {
        let mut a = mat![[8.0, 0.0], [0.0, 1.0]];
        let mut qg = Mat::<f64>::zeros(2, 3);
        qg[(0, 1)] = 4.0;
        let d = mb04dy(Mb04dyJob::Norm, a.as_mut(), qg.as_mut()).unwrap();
        assert_eq!(d, vec![8.0]);
        assert_eq!(a[(0, 0)], 1.0);
        assert_eq!(qg[(0, 1)], 0.0625);
        assert!(mb04dy(Mb04dyJob::None, a.as_mut(), qg.as_mut()).unwrap().is_empty());
    }
}
