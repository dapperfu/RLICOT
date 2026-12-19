//! AB09CX: optimal Hankel-norm approximation of a stable system with A in real Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab04::ab04md;
use crate::a::ab09::{ab09ax, Ab09axJob, Ab09bxResult, OrdSel, Stdom};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgelsx::dgelsx;
use crate::la::level3::dgemm;
use crate::m::mb01::{mb01sd, ScaleJob};
use crate::t::tb01::{tb01kd, tb01wd, Tb01ldJoba};
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut};

/// AB09CX: reduced order model `(Ar,Br,Cr,Dr)` of the stable system
/// `(A,B,C,D)`, `a` in real Schur form, by the optimal Hankel-norm
/// approximation method (balanced square-root minimal realization, then the
/// all-pass dilation step). `tol1` selects NR for `OrdSel::Auto`; `tol2`
/// (<= `tol1` when positive) sets the minimal realization order. On exit the
/// leading NR part of `a` is in real Schur form. The result's `nminr` is
/// the minimal realization order (Fortran IWORK(1)).
///
/// Errors: `Computation` 1 (A unstable / not Schur), 2 (HSV SVD failed),
/// 3 (Schur reduction / stable-unstable separation failed), 4 (the stable
/// part has an order different from NR).
///
/// Purpose: Hankel-norm kernel used by AB09CD.
/// Rationale: Same step order as the Fortran (AB09AX, AB04MD for discrete systems, DGELSX, MB01SD, TB01KD).
/// Assumptions: `a` is in real Schur form.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09cx(
    dico: Dico,
    ordsel: OrdSel,
    nr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09bxResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let fixord = ordsel == OrdSel::Fixed;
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
    if tol2 > 0.0 && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    if n.min(m).min(p) == 0 {
        return Ok(Ab09bxResult { nr: 0, nminr: 0, hsv: vec![0.0; n], iwarn: 0 });
    }
    let rtol = n as f64 * EPS;
    let srrtol = rtol.sqrt();
    let (mut t, mut ti) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
    let r = ab09ax(dico, Ab09axJob::Balanced, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), t.as_mut(), ti.as_mut(), tol2)?;
    let nminr = r.nr;
    let hsv = r.hsv;
    let mut iwarn = r.iwarn;
    let mut atol = rtol * hsv[0];
    let mut nr = nr;
    if fixord {
        if nr > nminr {
            nr = nminr;
            iwarn = 1;
        }
    } else {
        atol = tol1.max(atol);
        nr = hsv[..nminr].iter().take_while(|&&h| h > atol).count();
    }
    let fail3 = |_| Error::Computation { info: 3, reason: "the reduction to (ordered) real Schur form failed" };
    if nr == nminr {
        let mut u = Mat::<f64>::zeros(nminr, nminr);
        let (mut wr, mut wi) = (vec![0.0; nminr], vec![0.0; nminr]);
        tb01wd(
            a.as_mut().submatrix_mut(0, 0, nminr, nminr),
            b.as_mut().subrows_mut(0, nminr),
            c.as_mut().subcols_mut(0, nminr),
            u.as_mut(),
            &mut wr,
            &mut wi,
        )
        .map_err(fail3)?;
        return Ok(Ab09bxResult { nr, nminr, hsv, iwarn });
    }
    // Lower NR past HSV values equal (to sqrt(rtol)) to HSV(NR+1); KR is the multiplicity of SKP.
    let skp = hsv[nr];
    while nr > 0 && (hsv[nr - 1] - skp).abs() <= srrtol * skp {
        nr -= 1;
    }
    let mut kr = 1;
    for i in nr + 1..nminr {
        if (hsv[i] - skp).abs() > srrtol * skp {
            break;
        }
        kr += 1;
    }
    if discr {
        ab04md(
            Dico::Discrete,
            1.0,
            1.0,
            a.as_mut().submatrix_mut(0, 0, nminr, nminr),
            b.as_mut().subrows_mut(0, nminr),
            c.as_mut().subcols_mut(0, nminr),
            d.as_mut(),
        )?;
    }
    let nu = nminr - nr - kr;
    let na = nr + nu;
    let nkr1 = nminr.min(nr + kr);
    let mut b2 = b.as_ref().submatrix(nr, 0, kr, m).to_owned();
    let mut c2t = Mat::<f64>::zeros(kr.max(m), p);
    c2t.as_mut().submatrix_mut(0, 0, kr, p).copy_from(c.as_ref().submatrix(0, nr, p, kr).transpose());
    let mut hsvp = vec![0.0; na];
    let mut b1 = Mat::<f64>::zeros(na, m);
    let mut c1 = Mat::<f64>::zeros(p, na);
    if nr > 0 {
        hsvp[..nr].copy_from_slice(&hsv[..nr]);
        hsvp[nr..].copy_from_slice(&hsv[nkr1..nkr1 + nu]);
        let x = a.as_ref().submatrix(0, nkr1, nminr, nu).to_owned();
        a.as_mut().submatrix_mut(0, nr, nminr, nu).copy_from(&x);
        let x = a.as_ref().submatrix(nkr1, 0, nu, na).to_owned();
        a.as_mut().submatrix_mut(nr, 0, nu, na).copy_from(&x);
        let x = b.as_ref().submatrix(nkr1, 0, nu, m).to_owned();
        b.as_mut().submatrix_mut(nr, 0, nu, m).copy_from(&x);
        let x = c.as_ref().submatrix(0, nkr1, p, nu).to_owned();
        c.as_mut().submatrix_mut(0, nr, p, nu).copy_from(&x);
        b1.copy_from(b.as_ref().subrows(0, na));
        c1.copy_from(c.as_ref().subcols(0, na));
    }
    dgelsx(b2.as_mut(), c2t.as_mut(), &vec![false; m], rtol);
    let u = c2t.as_ref().submatrix(0, 0, m, p).transpose().to_owned();
    for j in 0..m {
        for i in 0..p {
            d[(i, j)] += skp * u[(i, j)];
        }
    }
    if nr > 0 {
        let skp2 = skp * skp;
        let hsvp2: Vec<f64> = hsvp.iter().map(|h| 1.0 / (h * h - skp2)).collect();
        mb01sd(ScaleJob::Columns, c.as_mut().subcols_mut(0, na), &[], &hsvp)?;
        dgemm(Trans::No, Trans::Yes, -skp, u.as_ref(), b1.as_ref(), 1.0, c.as_mut().subcols_mut(0, na));
        mb01sd(ScaleJob::Rows, b.as_mut().subrows_mut(0, na), &hsvp, &[])?;
        dgemm(Trans::Yes, Trans::No, -skp, c1.as_ref(), u.as_ref(), 1.0, b.as_mut().subrows_mut(0, na));
        mb01sd(ScaleJob::Rows, b.as_mut().subrows_mut(0, na), &hsvp2, &[])?;
        for j in 1..na {
            for i in 0..j {
                let s = a[(i, j)];
                a[(i, j)] = a[(j, i)];
                a[(j, i)] = s;
            }
        }
        let bb = b.as_ref().subrows(0, na).to_owned();
        dgemm(Trans::No, Trans::Yes, -1.0, bb.as_ref(), b1.as_ref(), -1.0, a.as_mut().submatrix_mut(0, 0, na, na));
        let mut uu = Mat::<f64>::zeros(na, na);
        let (mut wr, mut wi) = (vec![0.0; na], vec![0.0; na]);
        let ndim = tb01kd(
            Dico::Continuous,
            Stdom::Stable,
            Tb01ldJoba::General,
            0.0,
            a.as_mut().submatrix_mut(0, 0, na, na),
            b.as_mut().subrows_mut(0, na),
            c.as_mut().subcols_mut(0, na),
            uu.as_mut(),
            &mut wr,
            &mut wi,
        )
        .map_err(fail3)?;
        if ndim != nr {
            return Err(Error::Computation { info: 4, reason: "the stable part of the dilated system does not have order NR" });
        }
        if discr {
            ab04md(
                Dico::Continuous,
                1.0,
                1.0,
                a.as_mut().submatrix_mut(0, 0, nr, nr),
                b.as_mut().subrows_mut(0, nr),
                c.as_mut().subcols_mut(0, nr),
                d.as_mut(),
            )?;
        }
    }
    Ok(Ab09bxResult { nr, nminr, hsv, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn hankel_error_bound() {
        // Diagonal stable system; reduce to order 1. Error D-term is set by HSV(2).
        let mut a = mat![[-1.0, 0.0], [0.0, -3.0]];
        let mut b = mat![[1.0], [1.0]];
        let mut c = mat![[1.0, 1.0]];
        let mut d = mat![[0.0]];
        let r = ab09cx(Dico::Continuous, OrdSel::Fixed, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0, 0.0).unwrap();
        assert_eq!((r.nr, r.nminr), (1, 2));
        assert!(a[(0, 0)] < 0.0);
        // |G(0) - Gr(0)| <= sigma_2 (Hankel-norm bound for the infinity norm with D chosen).
        let g0 = 1.0 + 1.0 / 3.0;
        let gr0 = d[(0, 0)] - c[(0, 0)] * b[(0, 0)] / a[(0, 0)];
        assert!((g0 - gr0).abs() <= r.hsv[1] * (1.0 + 1e-10), "{g0} {gr0} {:?}", r.hsv);
    }

    #[test]
    fn rejects_tol2() {
        let (mut a, mut b, mut c, mut d) = (Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1));
        let r = ab09cx(Dico::Continuous, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 0.2);
        assert!(matches!(r, Err(Error::IllegalArgument("TOL2"))));
    }
}
