//! AB09BX: square-root (balancing-free) Singular Perturbation Approximation of a stable system with A in real Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{
    Ab09axJob, OrdSel, ab09ax_bfsolve, ab09ax_factors, ab09ax_hsv, ab09ax_orth, ab09ax_project, ab09dd,
};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::level3::dtrmm;
use crate::m::ma02::ma02ad;
use crate::types::{Diag, Dico, Part, Side, Trans, Uplo};
use faer::MatMut;

/// Result of [`ab09bx`].
#[derive(Debug, Clone)]
pub struct Ab09bxResult {
    /// Order NR of the reduced model.
    pub nr: usize,
    /// NMINR, the order of the minimal realization (Fortran IWORK(1)); 0 when NR = 0.
    pub nminr: usize,
    /// Hankel singular values, decreasing (zeros when the routine returns early, as HSV is then unset in the Fortran).
    pub hsv: Vec<f64>,
    /// IWARN = 1: the fixed order NR was reduced to 0 because HSV(NR) is negligible.
    pub iwarn: i32,
}

/// AB09BX: reduced order model `(Ar,Br,Cr,Dr)` of the stable system
/// `(A,B,C,D)`, `a` in real Schur form, by the square-root (`Balanced`) or
/// balancing-free square-root (`BalancingFree`) Singular Perturbation
/// Approximation. On exit the leading NR parts of `a`, `b`, `c` and all of
/// `d` hold the reduced model; if NR > 0 the leading NMINR-by-N part of `ti`
/// and N-by-NMINR part of `t` hold the truncation matrices (`ti`, `t` N-by-N).
/// `tol1` selects NR for `OrdSel::Auto`; `tol2` (<= `tol1` when positive)
/// the minimal-realization order NMINR.
///
/// Errors: `Computation` 1 (A unstable / not Schur, from SB03OU), 2 (SVD failed).
///
/// Purpose: SPA kernel used by AB09BD.
/// Rationale: Same LAPACK sequence as the Fortran; NR and NS blocks are orthonormalised and solved separately, then AB09DD.
/// Assumptions: `a` is in real Schur form (only its upper Hessenberg part is used in the projection).
/// Constraints: the AB09DD status is not checked, as in the Fortran.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09bx(
    dico: Dico,
    job: Ab09axJob,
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
) -> Result<Ab09bxResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let bal = job == Ab09axJob::Balanced;
    let mut fixord = ordsel == OrdSel::Fixed;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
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
    if tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09bxResult { nr: 0, nminr: 0, hsv: vec![0.0; n], iwarn: 0 };
    if n.min(m).min(p) == 0 {
        return Ok(res);
    }
    let rtol = n as f64 * EPS;
    let (scalec, scaleo) = ab09ax_factors(discr, a.as_ref(), b.as_ref(), c.as_ref(), ti.as_mut(), t.as_mut())?;
    let (sv, mut u, hsv) = ab09ax_hsv(ti.as_mut(), t.as_ref(), scalec, scaleo)?;
    let mut atol = rtol * hsv[0];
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
    res.hsv = hsv;
    if nr == 0 {
        // Fortran ignores the AB09DD status here.
        let _ = ab09dd(dico, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
        return Ok(res);
    }
    let mut nminr = nr;
    if nr < n {
        let atol = tol2.max(rtol * res.hsv[0]);
        nminr += res.hsv[nr..].iter().take_while(|&&h| h > atol).count();
    }
    let ns = nminr - nr;
    res.nr = nr;
    res.nminr = nminr;
    // TI' = R' * [V1 V2] in u; T = S * [U1 U2].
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
    // Fortran ignores the AB09DD status here.
    let _ = ab09dd(
        dico,
        nr,
        a.as_mut().submatrix_mut(0, 0, nminr, nminr),
        b.as_mut().submatrix_mut(0, 0, nminr, m),
        c.as_mut().submatrix_mut(0, 0, p, nminr),
        d.as_mut(),
    );
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;
    use faer::{Mat, mat};

    /// SPA preserves the DC gain D - C inv(A) B at every order.
    #[test]
    fn spa_keeps_dc_gain() {
        for job in [Ab09axJob::Balanced, Ab09axJob::BalancingFree] {
            for nr in 1..=3 {
                let mut a = mat![[-1.0, 0.3, 0.1], [0.0, -2.0, 0.2], [0.0, 0.0, -5.0]];
                let mut b = mat![[1.0], [1.0], [0.5]];
                let mut c = mat![[1.0, 1.0, 1.0]];
                let mut d = mat![[0.25]];
                let g0 = d[(0, 0)] - (&c * a.as_ref().partial_piv_lu().inverse() * &b)[(0, 0)];
                let (mut t, mut ti) = (Mat::zeros(3, 3), Mat::zeros(3, 3));
                let r = ab09bx(
                    Dico::Continuous, job, OrdSel::Fixed, nr, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(),
                    t.as_mut(), ti.as_mut(), 0.0, 0.0,
                )
                .unwrap();
                assert_eq!((r.nr, r.nminr), (nr, 3));
                let ar = a.as_ref().submatrix(0, 0, nr, nr).to_owned();
                let g = d[(0, 0)]
                    - (c.as_ref().submatrix(0, 0, 1, nr) * ar.as_ref().partial_piv_lu().inverse() * b.as_ref().submatrix(0, 0, nr, 1))[(0, 0)];
                assert!((g - g0).abs() < 1e-10, "{job:?} nr={nr}: {g} vs {g0}");
            }
        }
    }

    #[test]
    fn rejects_tol2_above_tol1() {
        let (mut a, mut b, mut c, mut d) = (Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1));
        let (mut t, mut ti) = (Mat::zeros(1, 1), Mat::zeros(1, 1));
        let r = ab09bx(
            Dico::Continuous, Ab09axJob::Balanced, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(),
            t.as_mut(), ti.as_mut(), 0.1, 0.2,
        );
        assert!(matches!(r, Err(Error::IllegalArgument("TOL2"))));
    }
}
