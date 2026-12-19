//! AB09KX: stable projection of V*G*W or conj(V)*G*conj(W) (SSS-AB09KX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrsyl::dtrsyl;
use crate::la::level3::dgemm;
use crate::s::sb04::sb04py;
use crate::t::tb01::tb01wd;
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

/// Kind of projection (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KxJob {
    /// 'N': stable projection of V*G*W.
    Normal,
    /// 'C': stable projection of conj(V)*G*conj(W).
    Conjugate,
}

/// A weight system `(A, B, C, D)` given in state-space form. On exit A is
/// in real Schur form and B, C are transformed accordingly (TB01WD).
pub struct WeightSys<'a> {
    pub a: MatMut<'a, f64>,
    pub b: MatMut<'a, f64>,
    pub c: MatMut<'a, f64>,
    pub d: MatRef<'a, f64>,
}

/// Purpose: Solve `a*X + isgn*X*b' = c` (DTRSYL 'N','T') with the
/// no-transpose DTRSYL. Returns the scale.
/// Rationale: With the reversal permutation J, `J*b'*J` is upper
/// quasi-triangular and `Y = X*J` solves `a*Y + isgn*Y*(J*b'*J) = c*J`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn trsyl_nt(isgn: i32, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<f64> {
    let n = b.nrows();
    let bt = Mat::from_fn(n, n, |i, j| b[(n - 1 - j, n - 1 - i)]);
    let mut y = Mat::from_fn(c.nrows(), n, |i, j| c[(i, n - 1 - j)]);
    let r = dtrsyl(isgn, a, bt.as_ref(), y.as_mut());
    if r.perturbed {
        return Err(Error::Computation { info: 1, reason: "perturbed" });
    }
    for j in 0..n {
        for i in 0..c.nrows() {
            c[(i, j)] = y[(i, n - 1 - j)];
        }
    }
    Ok(r.scale)
}

/// Purpose: Solve `a'*X + isgn*X*b = c` (DTRSYL 'T','N') with the
/// no-transpose DTRSYL, using `Y = J*X` and `J*a'*J` upper quasi-triangular.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn trsyl_tn(isgn: i32, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<f64> {
    let m = a.nrows();
    let at = Mat::from_fn(m, m, |i, j| a[(m - 1 - j, m - 1 - i)]);
    let mut y = Mat::from_fn(m, c.ncols(), |i, j| c[(m - 1 - i, j)]);
    let r = dtrsyl(isgn, at.as_ref(), b, y.as_mut());
    if r.perturbed {
        return Err(Error::Computation { info: 1, reason: "perturbed" });
    }
    for j in 0..c.ncols() {
        for i in 0..m {
            c[(i, j)] = y[(m - 1 - i, j)];
        }
    }
    Ok(r.scale)
}

/// IWARN check: does some eigenvalue fail to be (anti)stable as required.
fn bad_eigs(wr: &[f64], wi: &[f64], conjs: bool, discr: bool) -> bool {
    wr.iter().zip(wi).any(|(&r, &i)| match (conjs, discr) {
        (true, true) => r.hypot(i) >= 1.0,
        (true, false) => r >= 0.0,
        (false, true) => r.hypot(i) <= 1.0,
        (false, false) => r <= 0.0,
    })
}

fn ierr(e: Error, info: i32, reason: &'static str) -> Error {
    match e {
        Error::Computation { .. } => Error::Computation { info, reason },
        other => other,
    }
}

/// Purpose: AB09KX computes the state-space system `(A, BS, CS, DS)` of the
/// stable projection of `V*G*W` (job Normal) or `conj(V)*G*conj(W)` (job
/// Conjugate). `G = (A, B, C, D)` with `A` (N x N) in real Schur form and
/// stable; `v` (NV states, P x P) is the left weight, `w` (NW states, M x M)
/// the right weight, each `None` when absent (WEIGHT = 'N'/'L'/'R'/'B').
/// B, C, D are overwritten by BS, CS, DS; the weights are left in Schur form.
/// Returns IWARN: 1 if V, 2 if W, 3 if both are not completely
/// (anti)stable as required.
/// Constraints: INFO = 1/2: Schur reduction of AV/AW failed; INFO = 3/4:
/// the Sylvester equation for V/W had (almost) common eigenvalues.
/// Reference: Req: SSS-AB09KX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09kx<'b>(
    job: KxJob,
    dico: Dico,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut v: Option<WeightSys<'b>>,
    mut w: Option<WeightSys<'b>>,
) -> Result<i32> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if a.ncols() != n || b.nrows() != n {
        return Err(Error::IllegalArgument("A/B"));
    }
    if c.ncols() != n || d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("C/D"));
    }
    if let Some(s) = &v {
        let nv = s.a.nrows();
        if s.a.ncols() != nv || s.b.nrows() != nv || s.b.ncols() != p || s.c.nrows() != p || s.c.ncols() != nv
            || s.d.nrows() != p || s.d.ncols() != p
        {
            return Err(Error::IllegalArgument("V"));
        }
    }
    if let Some(s) = &w {
        let nw = s.a.nrows();
        if s.a.ncols() != nw || s.b.nrows() != nw || s.b.ncols() != m || s.c.nrows() != m || s.c.ncols() != nw
            || s.d.nrows() != m || s.d.ncols() != m
        {
            return Err(Error::IllegalArgument("W"));
        }
    }
    let mut iwarn = 0;
    if (v.is_none() && w.is_none()) || m.min(p) == 0 {
        return Ok(0);
    }
    let conjs = job == KxJob::Conjugate;
    let discr = dico == Dico::Discrete;
    for (k, s) in [v.as_mut(), w.as_mut()].into_iter().enumerate() {
        let Some(s) = s else { continue };
        let ns = s.a.nrows();
        if ns == 0 {
            continue;
        }
        let mut u = Mat::<f64>::zeros(ns, ns);
        let (mut wr, mut wi) = (vec![0.0; ns], vec![0.0; ns]);
        tb01wd(s.a.as_mut(), s.b.as_mut(), s.c.as_mut(), u.as_mut(), &mut wr, &mut wi)
            .map_err(|e| ierr(e, k as i32 + 1, "reduction to real Schur form failed"))?;
        if bad_eigs(&wr, &wi, conjs, discr) {
            iwarn += k as i32 + 1;
        }
    }
    let fail3 = |e| ierr(e, 3, "Sylvester equation for V failed");
    if let Some(s) = v {
        let nv = s.a.nrows();
        let (av, bv, cv, dv) = (s.a.as_ref(), s.b.as_ref(), s.c.as_ref(), s.d);
        let mut y = Mat::<f64>::zeros(nv, n);
        if conjs {
            dgemm(Trans::Yes, Trans::No, -1.0, cv, c.as_ref(), 0.0, y.as_mut());
            let scale = if discr {
                let r = sb04py(Trans::Yes, Trans::No, -1, av, a, y.as_mut()).map_err(fail3)?;
                if r.perturbed {
                    return Err(Error::Computation { info: 3, reason: "Sylvester equation for V failed" });
                }
                r.scale
            } else {
                trsyl_tn(1, av, a, y.as_mut()).map_err(fail3)?
            };
            let cn = dv.transpose() * c.as_ref();
            c.copy_from(&cn);
            let dn = dv.transpose() * d.as_ref();
            d.copy_from(&dn);
            let t = bv.transpose() * &y * (1.0 / scale);
            if discr {
                dgemm(Trans::No, Trans::No, 1.0, t.as_ref(), a, 1.0, c.as_mut());
                dgemm(Trans::No, Trans::No, 1.0, t.as_ref(), b.as_ref(), 1.0, d.as_mut());
            } else {
                let cn = c.as_ref() + &t;
                c.copy_from(&cn);
            }
        } else {
            dgemm(Trans::No, Trans::No, -1.0, bv, c.as_ref(), 0.0, y.as_mut());
            let r = dtrsyl(-1, av, a, y.as_mut());
            if r.perturbed {
                return Err(Error::Computation { info: 3, reason: "Sylvester equation for V failed" });
            }
            let cn = dv * c.as_ref() + cv * &y * (1.0 / r.scale);
            c.copy_from(&cn);
            let dn = dv * d.as_ref();
            d.copy_from(&dn);
        }
    }
    let fail4 = |e| ierr(e, 4, "Sylvester equation for W failed");
    if let Some(s) = w {
        let nw = s.a.nrows();
        let (aw, bw, cw, dw) = (s.a.as_ref(), s.b.as_ref(), s.c.as_ref(), s.d);
        if conjs {
            let mut y = Mat::<f64>::zeros(nw, n);
            dgemm(Trans::No, Trans::Yes, -1.0, bw, b.as_ref(), 0.0, y.as_mut());
            let scale = if discr {
                let r = sb04py(Trans::No, Trans::Yes, -1, aw, a, y.as_mut()).map_err(fail4)?;
                if r.perturbed {
                    return Err(Error::Computation { info: 4, reason: "Sylvester equation for W failed" });
                }
                r.scale
            } else {
                trsyl_nt(1, aw, a, y.as_mut()).map_err(fail4)?
            };
            let bn = b.as_ref() * dw.transpose();
            b.copy_from(&bn);
            let dn = d.as_ref() * dw.transpose();
            d.copy_from(&dn);
            let t = y.transpose() * cw.transpose() * (1.0 / scale);
            if discr {
                dgemm(Trans::No, Trans::No, 1.0, a, t.as_ref(), 1.0, b.as_mut());
                dgemm(Trans::No, Trans::No, 1.0, c.as_ref(), t.as_ref(), 1.0, d.as_mut());
            } else {
                let bn = b.as_ref() + &t;
                b.copy_from(&bn);
            }
        } else {
            let mut y = Mat::<f64>::zeros(n, nw);
            dgemm(Trans::No, Trans::No, 1.0, b.as_ref(), cw, 0.0, y.as_mut());
            let r = dtrsyl(-1, a, aw, y.as_mut());
            if r.perturbed {
                return Err(Error::Computation { info: 4, reason: "Sylvester equation for W failed" });
            }
            let bn = b.as_ref() * dw + &y * bw * (1.0 / r.scale);
            b.copy_from(&bn);
            let dn = d.as_ref() * dw;
            d.copy_from(&dn);
        }
    }
    Ok(iwarn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::Solve;
    use faer::mat;

    /// Transfer function value `C (sI - A)^{-1} B + D` at real `s`.
    fn tf(a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>, s: f64) -> Mat<f64> {
        let n = a.nrows();
        let si = Mat::<f64>::identity(n, n) * s - a;
        let x = si.full_piv_lu().solve(b);
        c * x + d
    }

    #[test]
    fn continuous_normal_right_weight_projection() {
        // G = 1/(s+1), W = (s+3)/(s-2) = 1 + 5/(s-2) (antistable part).
        let a = mat![[-1.0]];
        let mut b = mat![[1.0]];
        let mut c = mat![[1.0]];
        let mut d = mat![[0.0]];
        let (mut aw, mut bw, mut cw, dw) = (mat![[2.0]], mat![[1.0]], mat![[5.0]], mat![[1.0]]);
        let w = WeightSys { a: aw.as_mut(), b: bw.as_mut(), c: cw.as_mut(), d: dw.as_ref() };
        let iw = ab09kx(KxJob::Normal, Dico::Continuous, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), None, Some(w))
            .unwrap();
        assert_eq!(iw, 0);
        // Stable part of (s+3)/((s+1)(s-2)) is (-2/3)/(s+1).
        let g = tf(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.5);
        assert!((g[(0, 0)] - (-2.0 / 3.0) / 1.5).abs() < 1e-13);
    }

    #[test]
    fn continuous_conjugate_left_weight_projection() {
        // V = 1 + 1/(s+2); conj(V)(s) = V(-s) = 1 + 1/(2-s). G = 1/(s+1).
        let a = mat![[-1.0]];
        let mut b = mat![[1.0]];
        let mut c = mat![[1.0]];
        let mut d = mat![[0.0]];
        let (mut av, mut bv, mut cv, dv) = (mat![[-2.0]], mat![[1.0]], mat![[1.0]], mat![[1.0]]);
        let v = WeightSys { a: av.as_mut(), b: bv.as_mut(), c: cv.as_mut(), d: dv.as_ref() };
        let iw = ab09kx(KxJob::Conjugate, Dico::Continuous, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), Some(v), None)
            .unwrap();
        assert_eq!(iw, 0);
        // (3-s)/((2-s)(s+1)): residue at s=-1 is 4/3.
        let g = tf(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.5);
        assert!((g[(0, 0)] - (4.0 / 3.0) / 1.5).abs() < 1e-13);
    }

    #[test]
    fn warns_on_wrong_weight_stability() {
        let a = mat![[-1.0]];
        let (mut b, mut c, mut d) = (mat![[1.0]], mat![[1.0]], mat![[0.0]]);
        let (mut aw, mut bw, mut cw, dw) = (mat![[-2.0]], mat![[1.0]], mat![[1.0]], mat![[1.0]]);
        let w = WeightSys { a: aw.as_mut(), b: bw.as_mut(), c: cw.as_mut(), d: dw.as_ref() };
        let iw = ab09kx(KxJob::Normal, Dico::Continuous, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), None, Some(w))
            .unwrap();
        assert_eq!(iw, 2);
    }

    #[test]
    fn transposed_sylvester_helpers() {
        let a = mat![[1.0, 2.0, 0.3], [-1.0, 1.0, 0.5], [0.0, 0.0, 3.0]];
        let b = mat![[-4.0, 1.0], [0.0, -5.0]];
        let c0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let mut x = c0.clone();
        let s = trsyl_nt(1, a.as_ref(), b.as_ref(), x.as_mut()).unwrap();
        assert!((&a * &x + &x * b.transpose() - &c0 * s).norm_max() < 1e-12);
        let c1 = c0.transpose().to_owned();
        let mut x = c1.clone();
        let s = trsyl_tn(1, b.as_ref(), a.as_ref(), x.as_mut()).unwrap();
        assert!((b.transpose() * &x + &x * &a - &c1 * s).norm_max() < 1e-12);
    }
}
