//! SB16BD: coprime-factorization based reduction of a state-feedback-observer controller (SSS-SB16BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ad, ab09bd, Ab09axJob, OrdSel, ReductionJob};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::s::sb08::{sb08gd, sb08hd};
use crate::s::sb16::Sb16cyJobcf;
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

/// Result of [`sb16bd`].
#[derive(Debug, Clone)]
pub struct Sb16bdResult {
    /// NCR: order of the reduced controller.
    pub ncr: usize,
    /// HSV: Hankel singular values of the extended system (length N; zeros when no reduction ran).
    pub hsv: Vec<f64>,
    /// IWARN: 0, or 1 (NCR > minimal order, NCR lowered).
    pub iwarn: i32,
}

/// SB16BD: reduced order controller `(Ac, Bc, Cc, Dc)` of the controller
/// built from `(A, B, C, D)` with state feedback `F` (m-by-n) and observer
/// gain `G` (n-by-p), by B&T or SPA reduction of the left or right coprime
/// factors. On exit the leading NCR parts hold `Ac` in `a`, `Bc` in `g`
/// (NCR-by-P), `Cc` in `f` (M-by-NCR), and `dc` (M-by-P) holds `Dc`. `d`
/// (P-by-M) is used only when `withd`.
///
/// When the input `ncr` equals N (also with `OrdSel::Auto`, as in the
/// Fortran), only `Ac = A + B*F + G*(C+D*F)` is formed; `f`, `g`, `dc` are unchanged.
///
/// Errors (`Computation { info }`): left: 1 Schur form of A+G*C failed, 2
/// A+G*C not stable, 3 HSV failed; right: 4 Schur form of A+B*F failed, 5
/// A+B*F not stable, 3 HSV failed. As in the Fortran, a singular (1) or
/// ill-conditioned (2) denominator feedthrough in SB08GD/SB08HD also returns
/// INFO 1 / 2.
///
/// Purpose: Port of SLICOT SB16BD.
/// Rationale: Same steps as the Fortran: form the extended system, AB09AD or
/// AB09BD on it, SB08GD / SB08HD to form the reduced controller.
/// Assumptions: A+B*F and A+G*C are stable.
/// Constraints: no workspace arguments.
/// Reference: Req: SSS-SB16BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb16bd(
    dico: Dico,
    withd: bool,
    jobmr: ReductionJob,
    jobcf: Sb16cyJobcf,
    equil: Equil,
    ordsel: OrdSel,
    ncr: usize,
    mut a: MatMut<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    mut f: MatMut<'_, f64>,
    mut g: MatMut<'_, f64>,
    mut dc: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Sb16bdResult> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let fixord = ordsel == OrdSel::Fixed;
    let bta = matches!(jobmr, ReductionJob::Bta | ReductionJob::BtaFree);
    let left = jobcf == Sb16cyJobcf::Left;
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
    if dc.nrows() != m || dc.ncols() != p {
        return Err(Error::IllegalArgument("DC"));
    }
    if !fixord && tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Sb16bdResult { ncr: 0, hsv: vec![0.0; n], iwarn: 0 };
    if n.min(m).min(p) == 0 || (fixord && bta && ncr == 0) {
        return Ok(res);
    }
    if ncr == n {
        // Ac = A + B*F + G*(C + D*F).
        let mut cw = c.to_owned();
        if withd {
            dgemm(Trans::No, Trans::No, 1.0, d, f.as_ref(), 1.0, cw.as_mut());
        }
        dgemm(Trans::No, Trans::No, 1.0, g.as_ref(), cw.as_ref(), 1.0, a.as_mut());
        dgemm(Trans::No, Trans::No, 1.0, b, f.as_ref(), 1.0, a.as_mut());
        res.ncr = n;
        return Ok(res);
    }
    let job = if matches!(jobmr, ReductionJob::Bta | ReductionJob::Spa) { Ab09axJob::Balanced } else { Ab09axJob::BalancingFree };
    let sb08_err = |e: Error| match e {
        Error::Computation { .. } => Error::Computation { info: 1, reason: "the denominator feedthrough matrix is singular" },
        e => e,
    };
    let ill = || Error::Computation { info: 2, reason: "the denominator feedthrough matrix is numerically singular" };

    if left {
        // Ge = [ N_left M_left ] = ( A+G*C | G  B+G*D ; F | 0  I ).
        dgemm(Trans::No, Trans::No, 1.0, g.as_ref(), c, 1.0, a.as_mut());
        let mut be = Mat::<f64>::zeros(n, p + m);
        be.as_mut().submatrix_mut(0, 0, n, p).copy_from(g.as_ref());
        be.as_mut().submatrix_mut(0, p, n, m).copy_from(b);
        if withd {
            dgemm(Trans::No, Trans::No, 1.0, g.as_ref(), d, 1.0, be.as_mut().submatrix_mut(0, p, n, m));
        }
        let mut de = Mat::<f64>::zeros(m, p + m);
        for i in 0..m {
            de[(i, p + i)] = 1.0;
        }
        let (nr, hsv, iwarn) = if bta {
            let r = ab09ad(dico, job, equil, ordsel, ncr, a.as_mut(), be.as_mut(), f.as_mut(), tol1)?;
            (r.nr, r.hsv, r.iwarn)
        } else {
            let r = ab09bd(dico, job, equil, ordsel, ncr, a.as_mut(), be.as_mut(), f.as_mut(), de.as_mut(), tol1, tol2)?;
            (r.nr, r.hsv, r.iwarn)
        };
        res.ncr = nr;
        res.hsv = hsv;
        res.iwarn = iwarn;
        // Kr = inv(M_leftr) * N_leftr.
        let br = be.as_ref().submatrix(0, p, nr, m).to_owned();
        let (mut de1, mut de2) = de.as_mut().split_at_col_mut(p);
        let (_, warn) = sb08gd(
            a.as_mut().submatrix_mut(0, 0, nr, nr),
            be.as_mut().submatrix_mut(0, 0, nr, p),
            f.as_mut().submatrix_mut(0, 0, m, nr),
            de1.as_mut(),
            br.as_ref(),
            de2.as_mut(),
        )
        .map_err(sb08_err)?;
        g.as_mut().submatrix_mut(0, 0, nr, p).copy_from(be.as_ref().submatrix(0, 0, nr, p));
        dc.copy_from(de1.as_ref());
        if warn {
            return Err(ill());
        }
    } else {
        // Ge = [ N_right ; M_right ] = ( A+B*F | G ; F | 0 ; C+D*F | I ).
        dgemm(Trans::No, Trans::No, 1.0, b, f.as_ref(), 1.0, a.as_mut());
        let mut ce = Mat::<f64>::zeros(m + p, n);
        ce.as_mut().submatrix_mut(0, 0, m, n).copy_from(f.as_ref());
        ce.as_mut().submatrix_mut(m, 0, p, n).copy_from(c);
        if withd {
            dgemm(Trans::No, Trans::No, 1.0, d, f.as_ref(), 1.0, ce.as_mut().submatrix_mut(m, 0, p, n));
        }
        let mut de = Mat::<f64>::zeros(m + p, p);
        for i in 0..p {
            de[(m + i, i)] = 1.0;
        }
        let shift = |e: Error| match e {
            Error::Computation { info, reason } if info != 3 => Error::Computation { info: info + 3, reason },
            e => e,
        };
        let (nr, hsv, iwarn) = if bta {
            let r = ab09ad(dico, job, equil, ordsel, ncr, a.as_mut(), g.as_mut(), ce.as_mut(), tol1).map_err(shift)?;
            (r.nr, r.hsv, r.iwarn)
        } else {
            let r = ab09bd(dico, job, equil, ordsel, ncr, a.as_mut(), g.as_mut(), ce.as_mut(), de.as_mut(), tol1, tol2).map_err(shift)?;
            (r.nr, r.hsv, r.iwarn)
        };
        res.ncr = nr;
        res.hsv = hsv;
        res.iwarn = iwarn;
        // Kr = N_rightr * inv(M_rightr).
        let cr = ce.as_ref().submatrix(m, 0, p, nr).to_owned();
        let (mut de1, mut de2) = de.as_mut().split_at_row_mut(m);
        let (_, warn) = sb08hd(
            a.as_mut().submatrix_mut(0, 0, nr, nr),
            g.as_mut().submatrix_mut(0, 0, nr, p),
            ce.as_mut().submatrix_mut(0, 0, m, nr),
            de1.as_mut(),
            cr.as_ref(),
            de2.as_mut(),
        )
        .map_err(sb08_err)?;
        f.as_mut().submatrix_mut(0, 0, m, nr).copy_from(ce.as_ref().submatrix(0, 0, m, nr));
        dc.copy_from(de1.as_ref());
        if warn {
            return Err(ill());
        }
    }
    Ok(res)
}
