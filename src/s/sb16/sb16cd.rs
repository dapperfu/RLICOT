//! SB16CD: coprime-factorization based state-feedback controller reduction (SSS-SB16CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ix, Ab09axJob, OrdSel, ReductionJob};
use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::s::sb16::{sb16cy, Sb16cyJobcf};
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

/// Result of [`sb16cd`].
#[derive(Debug, Clone)]
pub struct Sb16cdResult {
    /// NCR: order of the reduced controller.
    pub ncr: usize,
    /// HSV: frequency-weighted Hankel singular values, decreasing (length N; zeros on quick return).
    pub hsv: Vec<f64>,
    /// IWARN: 0, or 1 (NCR > minimal order, NCR lowered).
    pub iwarn: i32,
}

/// SB16CD: reduced order controller `(Ac, Bc, Cc)` of the state-feedback /
/// full-observer controller of `(A, B, C, D)` with gains `F` (m-by-n) and
/// `G` (n-by-p), by the (balancing-free) square-root B&T reduction of the
/// left or right coprime factors. On exit the leading NCR parts hold
/// `Ac` in `a`, `Bc` in `g` (NCR-by-P) and `Cc` in `f` (M-by-NCR); `b` and `c`
/// are overwritten by the reduced B and C. `d` (P-by-M) is used only when
/// `withd`. `ncr` is the desired order for `OrdSel::Fixed`.
///
/// Errors (`Computation { info }`): 1-5 as in [`sb16cy`], 6 Hankel singular
/// value computation failed.
///
/// Purpose: Port of SLICOT SB16CD.
/// Rationale: Same steps as the Fortran: SB16CY Grammian factors, AB09IX
/// truncation ('NotSchur'), then Bc = TI*G, Cc = F*T, Ac = Ar + Bc*(Cr+D*Cc) + Br*Cc.
/// Assumptions: A+B*F and A+G*C are stable.
/// Constraints: no workspace arguments; TOL is used as both AB09IX tolerances.
/// Reference: Req: SSS-SB16CD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb16cd(
    dico: Dico,
    withd: bool,
    jobmr: Ab09axJob,
    jobcf: Sb16cyJobcf,
    ordsel: OrdSel,
    ncr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    mut f: MatMut<'_, f64>,
    mut g: MatMut<'_, f64>,
    tol: f64,
) -> Result<Sb16cdResult> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let fixord = ordsel == OrdSel::Fixed;
    if fixord && ncr > n {
        return Err(Error::IllegalArgument("NCR"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if withd && (d.nrows() != p || d.ncols() != m) {
        return Err(Error::IllegalArgument("D"));
    }
    if f.nrows() != m || f.ncols() != n {
        return Err(Error::IllegalArgument("F"));
    }
    if g.nrows() != n || g.ncols() != p {
        return Err(Error::IllegalArgument("G"));
    }
    let mut res = Sb16cdResult { ncr: 0, hsv: vec![0.0; n], iwarn: 0 };
    if n.min(m).min(p) == 0 || (fixord && ncr == 0) {
        return Ok(res);
    }

    // Cholesky factors S (TI) and R (T) of the coprime-factor Grammians.
    let mut ti = Mat::<f64>::zeros(n, n);
    let mut t = Mat::<f64>::zeros(n, n);
    let sc = sb16cy(dico, jobcf, a.as_ref(), b.as_ref(), c.as_ref(), f.as_ref(), g.as_ref(), ti.as_mut(), t.as_mut())?;

    // B&T reduction of (A, B, C); D is not referenced by the B&T methods.
    let job = match jobmr {
        Ab09axJob::Balanced => ReductionJob::Bta,
        Ab09axJob::BalancingFree => ReductionJob::BtaFree,
    };
    let mut dummy = Mat::<f64>::zeros(p, m);
    let r = ab09ix(dico, job, false, ordsel, ncr, sc.scalec, sc.scaleo, a.as_mut(), b.as_mut(), c.as_mut(), dummy.as_mut(), ti.as_mut(), t.as_mut(), tol, tol)
        .map_err(|e| match e {
            Error::Computation { .. } => Error::Computation { info: 6, reason: "the computation of Hankel singular values failed" },
            e => e,
        })?;
    let nr = r.nr;
    res.ncr = nr;
    res.hsv = r.hsv;
    res.iwarn = r.iwarn;

    // Bc = TI*G, Cc = F*T.
    let gw = g.as_ref().to_owned();
    dgemm(Trans::No, Trans::No, 1.0, ti.as_ref().submatrix(0, 0, nr, n), gw.as_ref(), 0.0, g.as_mut().submatrix_mut(0, 0, nr, p));
    let fw = f.as_ref().to_owned();
    dgemm(Trans::No, Trans::No, 1.0, fw.as_ref(), t.as_ref().submatrix(0, 0, n, nr), 0.0, f.as_mut().submatrix_mut(0, 0, m, nr));

    // Ac = Ar + Bc*(Cr + D*Cc) + Br*Cc.
    let mut cw = c.as_ref().submatrix(0, 0, p, nr).to_owned();
    if withd {
        dgemm(Trans::No, Trans::No, 1.0, d, f.as_ref().submatrix(0, 0, m, nr), 1.0, cw.as_mut());
    }
    dgemm(Trans::No, Trans::No, 1.0, g.as_ref().submatrix(0, 0, nr, p), cw.as_ref(), 1.0, a.as_mut().submatrix_mut(0, 0, nr, nr));
    dgemm(Trans::No, Trans::No, 1.0, b.as_ref().submatrix(0, 0, nr, m), f.as_ref().submatrix(0, 0, m, nr), 1.0, a.as_mut().submatrix_mut(0, 0, nr, nr));
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn full_order_scalar() {
        // Full order keeps the controller transfer function; for n = 1 the
        // basis is a scalar, so Bc*Cc and Ac are invariant.
        let mut a = mat![[1.0]];
        let mut b = mat![[1.0]];
        let mut c = mat![[1.0]];
        let d = mat![[0.0]];
        let mut f = mat![[-3.0]];
        let mut g = mat![[-2.0]];
        let r = sb16cd(Dico::Continuous, false, Ab09axJob::Balanced, Sb16cyJobcf::Left, OrdSel::Fixed, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), f.as_mut(), g.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncr, 1);
        assert!((a[(0, 0)] - (1.0 - 3.0 - 2.0)).abs() < 1e-13);
        assert!((g[(0, 0)] * f[(0, 0)] - 6.0).abs() < 1e-13);
    }
}
