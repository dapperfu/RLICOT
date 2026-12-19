//! MB05MY: real Schur form, eigenvalues and right eigenvectors of the Schur
//! matrix of a real general matrix (SSS-MB05MY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlacpy, dlascl, PRECISION, SAFE_MIN};
use crate::la::dgebal::{dgebal, BalanceJob as LaBalance};
use crate::la::dgees::lahqr;
use crate::la::dgehrd::dgehrd;
use crate::la::dlange::{dlange, Norm};
use crate::la::dorghr::dorghr;
use crate::la::dtrevc::dtrevc_right;
use crate::types::Part;
use faer::MatMut;

/// Balancing used by MB05MY (Fortran BALANC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mb05myBalance {
    /// 'N': no balancing.
    None,
    /// 'S': diagonal scaling of A.
    Scale,
}

/// Output of [`mb05my`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mb05my {
    /// Real parts of the eigenvalues.
    pub wr: Vec<f64>,
    /// Imaginary parts (complex pairs consecutive, positive part first).
    pub wi: Vec<f64>,
    /// Scaling factors applied by the balancing (Fortran DWORK(2:N+1) for 'S'; ones for 'N').
    pub scale: Vec<f64>,
}

/// Scale `v` by `cto / cfrom` as DLASCL('G') does.
fn scl(cfrom: f64, cto: f64, v: &mut [f64]) -> Result<()> {
    let n = v.len();
    dlascl(Part::Full, cfrom, cto, MatMut::from_column_major_slice_mut(v, n, 1))
}

/// MB05MY: reduce the n x n `a` (balanced if asked) to real Schur form
/// `T = Q' A Q`, returning `T` in `a`, `Q` in `q`, the right eigenvectors of
/// `T` (DTREVC, HOWMNY = 'A') in `r`, and the eigenvalues.
/// `T` refers to the internally scaled `A` when `max|A|` was outside
/// `[sqrt(safmin)/eps, eps/sqrt(safmin)]`, as in the Fortran (only `wr`, `wi`
/// are scaled back).
///
/// Purpose: Eigendecomposition step of the matrix exponential MB05MD.
/// Rationale: Faithful port: DGEBAL, DGEHRD, DORGHR, DHSEQR, DTREVC.
/// Constraints: DHSEQR is DLAHQR (the LAPACK path for n < 75; larger n give a
/// valid Schur form that may differ from LAPACK's multishift result).
/// `Computation(i)` if the QR algorithm failed: eigenvalues `i..n` (1-based
/// `i+1..n`) have converged.
/// Reference: Req: SSS-MB05MY, plans/20261218_173616_complete-slicot-port.md
pub fn mb05my(balanc: Mb05myBalance, mut a: MatMut<'_, f64>, mut r: MatMut<'_, f64>, mut q: MatMut<'_, f64>) -> Result<Mb05my> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if r.nrows() != n || r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    let mut out = Mb05my { wr: vec![0.0; n], wi: vec![0.0; n], scale: vec![1.0; n] };
    if n == 0 {
        return Ok(out);
    }
    let eps = PRECISION;
    let smlnum = SAFE_MIN.sqrt() / eps;
    let bignum = 1.0 / smlnum;
    let anrm = dlange(Norm::Max, a.as_ref());
    let cscale = if anrm > 0.0 && anrm < smlnum {
        Some(smlnum)
    } else if anrm > bignum {
        Some(bignum)
    } else {
        None
    };
    if let Some(cs) = cscale {
        dlascl(Part::Full, anrm, cs, a.as_mut())?;
    }
    let job = if balanc == Mb05myBalance::Scale { LaBalance::Scale } else { LaBalance::None };
    let bal = dgebal(job, a.as_mut())?;
    let (ilo, ihi) = (bal.ilo + 1, bal.ihi); // 1-based
    let tau = dgehrd(bal.ilo, bal.ihi, a.as_mut());
    dlacpy(Part::Lower, a.as_ref(), q.as_mut());
    let tau: Vec<f64> = (0..tau.nrows()).map(|i| tau[i]).collect();
    dorghr(ilo, ihi, q.as_mut(), &tau);
    // DHSEQR('S', 'V'): isolated eigenvalues, DLAHQR, clear below the subdiagonal.
    for i in (1..ilo).chain(ihi + 1..=n) {
        out.wr[i - 1] = a[(i - 1, i - 1)];
        out.wi[i - 1] = 0.0;
    }
    let mut info = 0;
    if ilo == ihi {
        out.wr[ilo - 1] = a[(ilo - 1, ilo - 1)];
        out.wi[ilo - 1] = 0.0;
    } else if ilo < ihi {
        info = lahqr(a.as_mut(), ilo, ihi, &mut out.wr, &mut out.wi, q.as_mut());
    }
    if n > 2 {
        for j in 0..n {
            for i in j + 2..n {
                a[(i, j)] = 0.0;
            }
        }
    }
    if info == 0 {
        dtrevc_right(a.as_ref(), r.as_mut());
    }
    if let Some(cs) = cscale {
        scl(cs, anrm, &mut out.wr[info..])?;
        scl(cs, anrm, &mut out.wi[info..])?;
        if info > 0 {
            scl(cs, anrm, &mut out.wr[..ilo - 1])?;
            scl(cs, anrm, &mut out.wi[..ilo - 1])?;
        }
    }
    if balanc == Mb05myBalance::Scale {
        out.scale = bal.scale;
    }
    if info > 0 {
        return Err(Error::Computation { info: info as i32, reason: "the QR algorithm failed to compute all eigenvalues" });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn schur_and_eigenvectors() {
        let n = 5;
        let a0 = Mat::from_fn(n, n, |i, j| (((7 * i + 3 * j * j + 1) % 11) as f64) - 5.0);
        let mut a = a0.clone();
        let mut r = Mat::<f64>::zeros(n, n);
        let mut q = Mat::<f64>::zeros(n, n);
        let o = mb05my(Mb05myBalance::None, a.as_mut(), r.as_mut(), q.as_mut()).unwrap();
        let qtaq: Mat<f64> = q.transpose() * &a0 * &q;
        assert!((&qtaq - &a).norm_max() < 1e-12);
        let tr: f64 = o.wr.iter().sum();
        let tra: f64 = (0..n).map(|i| a0[(i, i)]).sum();
        assert!((tr - tra).abs() < 1e-12);
    }
}
