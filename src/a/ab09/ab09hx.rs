//! AB09HX: stochastic balancing B&T / SPA reduction of a stable system in real Schur form (SSS-AB09HX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab04::ab04md;
use crate::a::ab09::{ab09ax_bfsolve, ab09ax_hsv, ab09ax_orth, ab09ax_project, ab09dd, ab09hy, OrdSel, ReductionJob};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::level3::dtrmm;
use crate::m::ma02::ma02ad;
use crate::types::{Diag, Dico, Part, Side, Trans, Uplo};
use faer::MatMut;

/// Result of [`ab09hx`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab09hxResult {
    /// Order NR of the reduced model.
    pub nr: usize,
    /// NMINR, order of the minimal realization (Fortran IWORK(1)).
    pub nminr: usize,
    /// Hankel singular values of the phase system, decreasing (length N).
    pub hsv: Vec<f64>,
    /// IWARN = 1: the fixed order NR was reduced to 0 because HSV(NR) is negligible.
    pub iwarn: i32,
    /// RCOND of U11 in the Riccati solution (Fortran DWORK(2)); 1 on quick return.
    pub ricond: f64,
}

/// Purpose: Port of SLICOT AB09HX. Reduce the stable system `(A,B,C,D)`, `a` in real
/// Schur form and `d` (p x m, p <= m) of full row rank, by stochastic balancing with
/// the B&T or SPA methods (`job`). On exit the leading NR parts of `a`, `b`, `c` and `d`
/// hold `(Ar,Br,Cr,Dr)`; if NR > 0 the leading N-by-NMINR part of `t` and NMINR-by-N
/// part of `ti` (both N x N) hold the truncation matrices.
/// Rationale: Same AB04MD / AB09HY / MB03UD / DGEQRF-DORGQR / DGETRS / AB09DD sequence
/// as the Fortran; shares the projection helpers of AB09AX.
/// Assumptions: For `Dico::Discrete` the bilinear transform is applied first and undone at the end.
/// Constraints: As in the Fortran, when NR = 0 with an SPA job, AB09DD is applied to the
/// (possibly bilinear-transformed) full system and D is not transformed back.
/// Errors `Computation{info}` 1..6 from AB09HY (1 also when the discrete transform fails), 7 SVD failure.
/// Reference: Req: SSS-AB09HX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09hx(
    dico: Dico,
    job: ReductionJob,
    ordsel: OrdSel,
    nr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut ti: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09hxResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let spa = matches!(job, ReductionJob::Spa | ReductionJob::SpaFree);
    let bal = matches!(job, ReductionJob::Bta | ReductionJob::Spa);
    let mut fixord = ordsel == OrdSel::Fixed;
    if p > m {
        return Err(Error::IllegalArgument("P"));
    }
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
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
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if t.nrows() != n || t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if ti.nrows() != n || ti.ncols() != n {
        return Err(Error::IllegalArgument("TI"));
    }
    if tol2 > 0.0 && !fixord && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09hxResult { nr: 0, nminr: 0, hsv: vec![0.0; n], iwarn: 0, ricond: 1.0 };
    if n.min(m).min(p) == 0 {
        return Ok(res);
    }
    if discr {
        ab04md(Dico::Discrete, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut())
            .map_err(|_| Error::Computation { info: 1, reason: "the state matrix A is not convergent" })?;
    }
    let hy = ab09hy(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), ti.as_mut(), t.as_mut())?;
    res.ricond = hy.rcond;
    let (sv, mut u, hsv) = ab09ax_hsv(ti.as_mut(), t.as_ref(), hy.scalec, hy.scaleo)
        .map_err(|_| Error::Computation { info: 7, reason: "the computation of Hankel singular values failed" })?;
    let toldef = n as f64 * EPS;
    let mut atol = toldef;
    let mut nr = nr;
    if fixord {
        if nr > 0 && hsv[nr - 1] <= atol {
            nr = 0;
            res.iwarn = 1;
            fixord = false;
        }
    } else {
        atol = tol1.max(atol);
        nr = 0;
    }
    if !fixord {
        nr = hsv.iter().take_while(|&&h| h > atol).count();
    }
    let mut nminr = nr;
    if nr < n {
        if spa {
            atol = tol2.max(toldef);
        }
        nminr += hsv[nr..].iter().take_while(|&&h| h > atol).count();
    }
    res.hsv = hsv;
    if nr == 0 {
        if spa {
            // Fortran ignores the AB09DD status here.
            let _ = ab09dd(Dico::Continuous, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
            res.nminr = nminr;
        }
        return Ok(res);
    }
    let ns = nminr - nr;
    res.nr = nr;
    res.nminr = nminr;
    // TI' = Ru' * [V1 V2] in u; T = Su * [U1 U2].
    dtrmm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, t.as_ref(), u.as_mut().submatrix_mut(0, 0, n, nminr));
    {
        let ut = ti.as_ref().submatrix(0, 0, nminr, n).to_owned();
        ma02ad(Part::Full, ut.as_ref(), t.as_mut().submatrix_mut(0, 0, n, nminr))?;
    }
    dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, sv.as_ref(), t.as_mut().submatrix_mut(0, 0, n, nminr));
    if bal {
        for j in 0..nr {
            let s = 1.0 / res.hsv[j].sqrt();
            for i in 0..n {
                t[(i, j)] *= s;
                u[(i, j)] *= s;
            }
        }
    } else {
        ab09ax_orth(t.as_mut().submatrix_mut(0, 0, n, nr));
        ab09ax_orth(u.as_mut().submatrix_mut(0, 0, n, nr));
    }
    if ns > 0 {
        ab09ax_orth(t.as_mut().submatrix_mut(0, nr, n, ns));
        ab09ax_orth(u.as_mut().submatrix_mut(0, nr, n, ns));
    }
    ma02ad(Part::Full, u.as_ref().submatrix(0, 0, n, nminr), ti.as_mut().submatrix_mut(0, 0, nminr, n))?;
    if !bal {
        ab09ax_bfsolve(0, nr, ti.as_mut(), t.as_ref());
        if ns > 0 {
            ab09ax_bfsolve(nr, ns, ti.as_mut(), t.as_ref());
        }
    }
    ab09ax_project(nminr, a.as_mut(), b.as_mut(), c.as_mut(), ti.as_ref(), t.as_ref());
    // IERR = 1 from AB09DD cannot occur here (Fortran note), so the status is ignored.
    let _ = ab09dd(
        Dico::Continuous,
        nr,
        a.as_mut().submatrix_mut(0, 0, nminr, nminr),
        b.as_mut().subrows_mut(0, nminr),
        c.as_mut().subcols_mut(0, nminr),
        d.as_mut(),
    );
    if discr {
        let _ = ab04md(
            Dico::Continuous,
            1.0,
            1.0,
            a.as_mut().submatrix_mut(0, 0, nr, nr),
            b.as_mut().subrows_mut(0, nr),
            c.as_mut().subcols_mut(0, nr),
            d.as_mut(),
        );
    }
    Ok(res)
}
