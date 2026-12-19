//! SB08DD: right coprime factorization with inner denominator (SSS-SB08DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::Stdom;
use crate::error::{Error, Result};
use crate::la::dlaexc::dlaexc;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlanv2::dlanv2;
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::level2::dtrmv;
use crate::la::level3::{dgemm, dtrmm};
use crate::s::sb01::sb01fy;
use crate::t::tb01::{tb01ld, Tb01ldJoba};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Result of [`sb08dd`] and [`crate::s::sb08::sb08fd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sb08ddOut {
    /// Order NQ of the factors Q and R.
    pub nq: usize,
    /// Order NR of the minimal realization of R (trailing NR-by-NR block).
    pub nr: usize,
    /// Number of violations of NORM(F) <= 10*NORM(A)/NORM(B) (Fortran IWARN).
    pub iwarn: usize,
}

/// Purpose: Port of SLICOT SB08DD. For `G = (A,B,C,D)` compute the stable
/// right coprime factorization `G = Q * R^-1` with inner R:
/// on exit `a`, `b`, `c`, `d` hold Q in their leading NQ parts, `cr` (m x n)
/// holds `F*Z` and `dr` (m x m) the upper triangular V.
/// Rationale: Same TB01LD / SB01FY / DLAEXC sequence as the Fortran so results match within rounding.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n, `d` p x m, `cr` m x n, `dr` m x m.
/// Constraints: As in the Fortran, DR is set to I only when min(m,p) > 0; with p = 0
/// the incoming `dr` is used (and updated) as is. Errors: `Computation{info:1}` Schur
/// reduction failed, `info:2` reordering failed, `info:3` controllable eigenvalue on the
/// stability boundary.
/// Reference: Req: SSS-SB08DD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb08dd(
    dico: Dico,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut cr: MatMut<'_, f64>,
    mut dr: MatMut<'_, f64>,
    tol: f64,
) -> Result<Sb08ddOut> {
    let discr = dico == Dico::Discrete;
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    sb08dd_check(&a, &b, &c, &d, &cr, &dr)?;
    let mut out = Sb08ddOut { nq: 0, nr: 0, iwarn: 0 };
    if m.min(p) > 0 {
        set_identity(dr.as_mut());
    }
    if n.min(m) == 0 {
        return Ok(out);
    }
    cr.fill(0.0);
    let bnorm = dlange(Norm::One, b.as_ref());
    let toler = if tol <= 0.0 { n as f64 * bnorm * dlamch(Mach::Eps) } else { tol };
    if bnorm <= toler {
        return Ok(out);
    }
    let rmax = 10.0 * dlange(Norm::One, a.as_ref()) / bnorm;
    let alpha = if discr { 1.0 } else { 0.0 };
    let mut z = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let nfp = tb01ld(dico, Stdom::Stable, Tb01ldJoba::General, alpha, a.as_mut(), b.as_mut(), c.as_mut(), z.as_mut(), &mut wr, &mut wi)?;

    out.nq = n;
    if nfp < n {
        // 1-based limits of the bottom diagonal block, as in the Fortran.
        let mut nlow = nfp + 1;
        let mut nsup = n;
        while nlow <= nsup {
            let ib = if nlow < nsup && a[(nsup - 1, nsup - 2)] != 0.0 { 2 } else { 1 };
            let l = nsup - ib + 1;
            if dlange(Norm::One, b.as_ref().subrows(l - 1, ib)) <= toler {
                nsup -= ib;
                continue;
            }
            let fy = match sb01fy(discr, a.as_ref().submatrix(l - 1, l - 1, ib, ib), b.as_ref().subrows(l - 1, ib)) {
                Ok(fy) => fy,
                Err(Error::Computation { info: 2, .. }) => {
                    return Err(Error::Computation { info: 3, reason: "A has a controllable eigenvalue on the stability boundary" })
                }
                // The Fortran ignores SB01FY INFO = 1 or 3 and goes on with whatever
                // F and V hold; that state cannot be reproduced, so report it instead.
                Err(e) => return Err(e),
            };
            let mut fi = fy.f;
            if dlange(Norm::One, fi.as_ref()) > rmax {
                out.iwarn += 1;
            }
            // A <- A + B*[0 FI].
            {
                let bt = b.as_ref().subrows(0, nsup).to_owned();
                dgemm(Trans::No, Trans::No, 1.0, bt.as_ref(), fi.as_ref(), 1.0, a.as_mut().submatrix_mut(0, l - 1, nsup, ib));
            }
            // F <- F + V*[0 FI] in CR.
            if discr {
                dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, dr.as_ref(), fi.as_mut());
            }
            for j in 0..ib {
                for i in 0..m {
                    cr[(i, l - 1 + j)] += fi[(i, j)];
                }
            }
            if discr {
                dtrmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, fy.v.as_ref(), b.as_mut());
                for i in 0..m {
                    let x = dr.as_mut().submatrix_mut(i, i, 1, m - i).row_mut(0).transpose_mut();
                    dtrmv(Uplo::Upper, Trans::Yes, Diag::NonUnit, fy.v.as_ref().submatrix(i, i, m - i, m - i), x);
                }
            }
            if ib == 2 {
                sb08dd_standardize(a.as_mut(), b.as_mut(), c.as_mut(), cr.as_mut(), l, nsup);
            }
            if nlow + ib <= nsup {
                sb08dd_move_block(a.as_mut(), b.as_mut(), c.as_mut(), cr.as_mut(), nlow, nsup - ib, nsup, ib)?;
            }
            nlow += ib;
        }
        out.nq = nsup;
        out.nr = nsup - nfp;
        zero_below_subdiagonal(a.as_mut(), out.nq);
    }
    // C <- C + D*F, D <- D*DR.
    let crq = cr.as_ref().subcols(0, out.nq).to_owned();
    dgemm(Trans::No, Trans::No, 1.0, d.as_ref(), crq.as_ref(), 1.0, c.as_mut().subcols_mut(0, out.nq));
    if discr {
        dtrmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, dr.as_ref(), d.as_mut());
    }
    Ok(out)
}

/// Purpose: Dimension checks shared by SB08DD and SB08FD.
/// Reference: Req: SSS-SB08DD, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn sb08dd_check(
    a: &MatMut<'_, f64>,
    b: &MatMut<'_, f64>,
    c: &MatMut<'_, f64>,
    d: &MatMut<'_, f64>,
    cr: &MatMut<'_, f64>,
    dr: &MatMut<'_, f64>,
) -> Result<()> {
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if cr.nrows() != m || cr.ncols() != n {
        return Err(Error::IllegalArgument("CR"));
    }
    if dr.nrows() != m || dr.ncols() != m {
        return Err(Error::IllegalArgument("DR"));
    }
    Ok(())
}

pub(crate) fn set_identity(mut x: MatMut<'_, f64>) {
    x.fill(0.0);
    for i in 0..x.nrows().min(x.ncols()) {
        x[(i, i)] = 1.0;
    }
}

/// DLASET('Lower', nq-2, nq-2, 0, 0, A(3,1)).
pub(crate) fn zero_below_subdiagonal(mut a: MatMut<'_, f64>, nq: usize) {
    for j in 0..nq.saturating_sub(2) {
        for i in j + 2..nq {
            a[(i, j)] = 0.0;
        }
    }
}

/// Purpose: Put the 2x2 block at 1-based row/column `l` in standard form (DLANV2) and
/// apply the rotation to A (up to column `nsup`), B, C and CR, as SB08DD/SB08FD do.
/// Reference: Req: SSS-SB08DD, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn sb08dd_standardize(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut cr: MatMut<'_, f64>,
    l: usize,
    nsup: usize,
) {
    let (i, k) = (l - 1, l);
    let r = dlanv2(a[(i, i)], a[(i, k)], a[(k, i)], a[(k, k)]);
    a[(i, i)] = r.a;
    a[(i, k)] = r.b;
    a[(k, i)] = r.c;
    a[(k, k)] = r.d;
    if l + 1 < nsup {
        drot_rows(a.as_mut(), i, k, l + 1..nsup, r.cs, r.sn);
    }
    drot_cols(a.as_mut(), i, k, 0..l - 1, r.cs, r.sn);
    let (m, p) = (b.ncols(), c.nrows());
    drot_rows(b.as_mut(), i, k, 0..m, r.cs, r.sn);
    drot_cols(c.as_mut(), i, k, 0..p, r.cs, r.sn);
    drot_cols(cr.as_mut(), i, k, 0..m, r.cs, r.sn);
}

/// Purpose: Move the trailing block of order `ib` that sits just after 1-based row `ncur`
/// up to row `nlow` by DLAEXC swaps, applying each swap to A (up to `nsup`), B, C and CR.
/// Errors: `Computation{info:2}` when a swap is rejected.
/// Reference: Req: SSS-SB08DD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb08dd_move_block(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut cr: MatMut<'_, f64>,
    nlow: usize,
    mut ncur: usize,
    nsup: usize,
    ib: usize,
) -> Result<()> {
    let p = c.nrows();
    while ncur >= nlow {
        let ib1 = if ncur > nlow && a[(ncur - 1, ncur - 2)] != 0.0 { 2 } else { 1 };
        let nb = ib1 + ib;
        let l0 = ncur - ib1; // 0-based L
        let mut z = Mat::<f64>::zeros(nb, nb);
        set_identity(z.as_mut());
        if !dlaexc(a.as_mut().submatrix_mut(l0, l0, nb, nb), Some(z.as_mut()), 0, ib1, ib) {
            return Err(Error::Computation { info: 2, reason: "the reordering of the real Schur form failed" });
        }
        let l1 = l0 + nb; // 0-based L1
        if l1 < nsup {
            let t = a.as_ref().submatrix(l0, l1, nb, nsup - l1).to_owned();
            dgemm(Trans::Yes, Trans::No, 1.0, z.as_ref(), t.as_ref(), 0.0, a.as_mut().submatrix_mut(l0, l1, nb, nsup - l1));
        }
        let t = a.as_ref().submatrix(0, l0, l0, nb).to_owned();
        dgemm(Trans::No, Trans::No, 1.0, t.as_ref(), z.as_ref(), 0.0, a.as_mut().submatrix_mut(0, l0, l0, nb));
        let t = b.as_ref().subrows(l0, nb).to_owned();
        dgemm(Trans::Yes, Trans::No, 1.0, z.as_ref(), t.as_ref(), 0.0, b.as_mut().subrows_mut(l0, nb));
        if p > 0 {
            let t = c.as_ref().subcols(l0, nb).to_owned();
            dgemm(Trans::No, Trans::No, 1.0, t.as_ref(), z.as_ref(), 0.0, c.as_mut().subcols_mut(l0, nb));
        }
        let t = cr.as_ref().subcols(l0, nb).to_owned();
        dgemm(Trans::No, Trans::No, 1.0, t.as_ref(), z.as_ref(), 0.0, cr.as_mut().subcols_mut(l0, nb));
        if ncur < ib1 + 1 {
            break;
        }
        ncur -= ib1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_dims() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 1);
        let mut c = Mat::<f64>::zeros(1, 2);
        let mut d = Mat::<f64>::zeros(1, 1);
        let mut cr = Mat::<f64>::zeros(1, 3);
        let mut dr = Mat::<f64>::zeros(1, 1);
        let r = sb08dd(Dico::Continuous, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), cr.as_mut(), dr.as_mut(), 0.0);
        assert_eq!(r, Err(Error::IllegalArgument("CR")));
    }

    #[test]
    fn unstable_scalar_reflected() {
        // A = 2, B = 1: the inner-denominator feedback reflects 2 to -2.
        let mut a = faer::mat![[2.0]];
        let mut b = faer::mat![[1.0]];
        let mut c = faer::mat![[1.0]];
        let mut d = faer::mat![[0.0]];
        let mut cr = Mat::<f64>::zeros(1, 1);
        let mut dr = Mat::<f64>::zeros(1, 1);
        let o = sb08dd(Dico::Continuous, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), cr.as_mut(), dr.as_mut(), 0.0).unwrap();
        assert_eq!((o.nq, o.nr), (1, 1));
        assert!((a[(0, 0)] + 2.0).abs() < 1e-12);
        assert!((cr[(0, 0)] + 4.0).abs() < 1e-12);
    }
}
