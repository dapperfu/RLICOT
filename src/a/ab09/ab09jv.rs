//! AB09JV: stable projection of V*G or conj(V)*G (SSS-AB09JV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::ab09jx::{ab09jx, EvType, Stdom};
use crate::error::{Error, Result};
use crate::la::dgges::dgges;
use crate::la::dlange::{dlange, Norm};
use crate::la::dtgsyl::dtgsyl;
use crate::la::dtrsyl::dtrsyl;
use crate::s::sb04::sb04py;
use crate::t::tb01::tb01wd;
use crate::types::{Dico, Trans};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// Projection to compute (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjJob {
    /// 'V': projection of V*G containing the poles of G.
    V,
    /// 'C': projection of conj(V)*G containing the poles of G.
    ConjV,
}

/// Form of EV (Fortran JOBEV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvForm {
    /// 'G': EV is a general square matrix.
    General,
    /// 'I': EV is the identity and is not referenced.
    Identity,
}

/// Feedthrough-free output pair `(CS, DS)` of [`ab09jv`].
#[derive(Debug, Clone)]
pub struct Ab09jvResult {
    /// `PV x N` output matrix CS of the projection.
    pub cs: Mat<f64>,
    /// `PV x M` feedthrough matrix DS of the projection.
    pub ds: Mat<f64>,
}

fn mm(dst: MatMut<'_, f64>, beta: Accum, l: MatRef<'_, f64>, r: MatRef<'_, f64>, alpha: f64) {
    matmul(dst, beta, l, r, alpha, Par::Seq);
}

fn err(info: i32, reason: &'static str) -> Error {
    Error::Computation { info, reason }
}

/// Purpose: AB09JV computes `(A, B, CS, DS)` of the stable projection of
/// V*G (`job = V`) or conj(V)*G (`job = ConjV`); BS = B is not returned.
/// `a` (N x N, real Schur), `b` (N x M), `c` (P x N), `d` (P x M) describe G;
/// `av`, `ev` (NV x NV; `ev` is `None` for `EvForm::Identity`), `bv`, `cv`,
/// `dv` describe V (`bv` NV x P, `cv` PV x NV, `dv` PV x P for job V;
/// `bv` NV x PV, `cv` P x NV, `dv` P x PV for ConjV). On exit `av`, `ev`,
/// `bv`, `cv` hold the condensed forms documented in the Fortran.
/// When P = 0 or PV = 0, V is not transformed and CS, DS are zero.
/// Rationale: ported step by step; DTRSYL with TRANA = 'T' is done by
/// reversing row/column order, which maps AV' to upper quasi-triangular form.
/// Constraints: INFO 1..4 map to `Error::Computation` with the same codes.
/// Reference: Req: SSS-AB09JV, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09jv(
    job: ProjJob,
    dico: Dico,
    jobev: EvForm,
    stbchk: bool,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    mut av: MatMut<'_, f64>,
    ev: Option<MatMut<'_, f64>>,
    mut bv: MatMut<'_, f64>,
    mut cv: MatMut<'_, f64>,
    dv: MatRef<'_, f64>,
) -> Result<Ab09jvResult> {
    let conjs = job == ProjJob::ConjV;
    let discr = dico == Dico::Discrete;
    let unitev = jobev == EvForm::Identity;
    let (n, m, p, nv) = (a.nrows(), b.ncols(), c.nrows(), av.nrows());
    let pv = if conjs { dv.ncols() } else { dv.nrows() };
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
    if av.ncols() != nv {
        return Err(Error::IllegalArgument("AV"));
    }
    let (mbv, pcv) = if conjs { (pv, p) } else { (p, pv) };
    let mut ev = match (unitev, ev) {
        (true, _) => None,
        (false, Some(e)) if e.nrows() == nv && e.ncols() == nv => Some(e),
        _ => return Err(Error::IllegalArgument("EV")),
    };
    if bv.nrows() != nv || bv.ncols() != mbv {
        return Err(Error::IllegalArgument("BV"));
    }
    if cv.nrows() != pcv || cv.ncols() != nv {
        return Err(Error::IllegalArgument("CV"));
    }
    if (conjs && dv.nrows() != p) || (!conjs && dv.ncols() != p) {
        return Err(Error::IllegalArgument("DV"));
    }
    let mut res = Ab09jvResult { cs: Mat::zeros(pv, n), ds: Mat::zeros(pv, m) };
    if p == 0 || pv == 0 {
        return Ok(res);
    }
    let mut alpha = if discr { 1.0 } else { 0.0 };
    let mut tolinf = f64::EPSILON;
    // op(DV): DV' for ConjV, DV for V.
    let dvop = if conjs { dv.transpose() } else { dv };
    mm(res.cs.as_mut(), Accum::Replace, dvop, c, 1.0);
    mm(res.ds.as_mut(), Accum::Replace, dvop, d, 1.0);

    if unitev {
        if nv > 0 {
            let mut u = Mat::<f64>::zeros(nv, nv);
            let (mut wr, mut wi) = (vec![0.0; nv], vec![0.0; nv]);
            let stdom = if conjs {
                alpha += tolinf.sqrt();
                Stdom::Stable
            } else {
                alpha -= tolinf.sqrt();
                Stdom::Unstable
            };
            tb01wd(av.as_mut(), bv.as_mut(), cv.as_mut(), u.as_mut(), &mut wr, &mut wi)
                .map_err(|_| err(1, "reduction of AV to real Schur form failed"))?;
            if stbchk {
                ab09jx(dico, stdom, EvType::Standard, alpha, &wr, &wi, None, tolinf)
                    .map_err(|_| err(4, "V has eigenvalues outside the required domain"))?;
            }
        }
        if conjs {
            // X0 = -CV'*C.
            let mut x = Mat::<f64>::zeros(nv, n);
            mm(x.as_mut(), Accum::Replace, cv.as_ref().transpose(), c, -1.0);
            if discr {
                // AV'*X*A - X = -scale*CV'*C.
                let r = sb04py(Trans::Yes, Trans::No, -1, av.as_ref(), a, x.as_mut())?;
                if r.perturbed {
                    return Err(err(3, "A has an eigenvalue reciprocal to one of AV"));
                }
                let mut t = Mat::<f64>::zeros(pv, n);
                mm(t.as_mut(), Accum::Replace, bv.as_ref().transpose(), x.as_ref(), 1.0 / r.scale);
                mm(res.cs.as_mut(), Accum::Add, t.as_ref(), a, 1.0);
                mm(res.ds.as_mut(), Accum::Add, t.as_ref(), b, 1.0);
            } else {
                // AV'*X + X*A = scale*X0, solved as (J AV' J)(J X) + (J X) A = J X0.
                let mut scale = 1.0;
                if n > 0 {
                    let t = Mat::<f64>::from_fn(nv, nv, |i, j| av[(nv - 1 - j, nv - 1 - i)]);
                    let mut y = Mat::<f64>::from_fn(nv, n, |i, j| x[(nv - 1 - i, j)]);
                    let r = dtrsyl(1, t.as_ref(), a, y.as_mut());
                    if r.perturbed {
                        return Err(err(3, "A and -AV have common eigenvalues"));
                    }
                    scale = r.scale;
                    x = Mat::from_fn(nv, n, |i, j| y[(nv - 1 - i, j)]);
                }
                mm(res.cs.as_mut(), Accum::Add, bv.as_ref().transpose(), x.as_ref(), 1.0 / scale);
            }
        } else {
            // AV*X - X*A + scale*BV*C = 0.
            let mut x = Mat::<f64>::zeros(nv, n);
            mm(x.as_mut(), Accum::Replace, bv.as_ref(), c, -1.0);
            let mut scale = 1.0;
            if n > 0 {
                let r = dtrsyl(-1, av.as_ref(), a, x.as_mut());
                if r.perturbed {
                    return Err(err(3, "A and AV have common eigenvalues"));
                }
                scale = r.scale;
            }
            mm(res.cs.as_mut(), Accum::Add, cv.as_ref(), x.as_ref(), 1.0 / scale);
        }
        return Ok(res);
    }

    let mut ev = ev.take().unwrap();
    if nv > 0 {
        tolinf *= dlange(Norm::One, ev.as_ref());
        let fail1 = |_| err(1, "reduction of (AV,EV) to generalized Schur form failed");
        if conjs {
            alpha += tolinf.sqrt();
            for i in 0..nv {
                for j in i + 1..nv {
                    let t = av[(i, j)];
                    av[(i, j)] = av[(j, i)];
                    av[(j, i)] = t;
                    let t = ev[(i, j)];
                    ev[(i, j)] = ev[(j, i)];
                    ev[(j, i)] = t;
                }
            }
            let (g, evtype) = if discr {
                (dgges(ev.as_mut(), av.as_mut()).map_err(fail1)?, EvType::Reciprocal)
            } else {
                (dgges(av.as_mut(), ev.as_mut()).map_err(fail1)?, EvType::Generalized)
            };
            if stbchk {
                ab09jx(dico, Stdom::Stable, evtype, alpha, &g.alphar, &g.alphai, Some(&g.beta), tolinf)
                    .map_err(|_| err(4, "(AV,EV) is not completely stable"))?;
            }
            let t = bv.to_owned();
            mm(bv.as_mut(), Accum::Replace, g.z.transpose(), t.as_ref(), 1.0);
            let t = cv.to_owned();
            mm(cv.as_mut(), Accum::Replace, t.as_ref(), g.q.as_ref(), 1.0);
        } else {
            alpha -= tolinf.sqrt();
            let g = dgges(av.as_mut(), ev.as_mut()).map_err(fail1)?;
            if stbchk {
                ab09jx(dico, Stdom::Unstable, EvType::Generalized, alpha, &g.alphar, &g.alphai, Some(&g.beta), tolinf)
                    .map_err(|_| err(4, "(AV,EV) is not completely unstable"))?;
            }
            let t = bv.to_owned();
            mm(bv.as_mut(), Accum::Replace, g.q.transpose(), t.as_ref(), 1.0);
            let t = cv.to_owned();
            mm(cv.as_mut(), Accum::Replace, t.as_ref(), g.z.as_ref(), 1.0);
        }
    }
    let mut x = Mat::<f64>::zeros(nv, n);
    let mut f = Mat::<f64>::zeros(nv, n);
    let fail2 = |_| err(2, "the Sylvester equation has common generalized eigenvalues");
    if conjs {
        mm(x.as_mut(), Accum::Replace, cv.as_ref().transpose(), c, 1.0);
        if discr {
            // EV'*X - Y*A = scale*CV'*C, AV'*X - Y = 0 (AV, EV hold the transposes).
            let mut scale = 1.0;
            if n > 0 {
                let e = Mat::<f64>::identity(n, n);
                scale = dtgsyl(ev.as_ref(), a, x.as_mut(), av.as_ref(), e.as_ref(), f.as_mut()).map_err(fail2)?;
            }
            let mut t = Mat::<f64>::zeros(pv, n);
            mm(t.as_mut(), Accum::Replace, bv.as_ref().transpose(), x.as_ref(), 1.0 / scale);
            mm(res.cs.as_mut(), Accum::Add, t.as_ref(), a, 1.0);
            mm(res.ds.as_mut(), Accum::Add, t.as_ref(), b, 1.0);
        } else {
            // AV'*X - Y*A = -scale*CV'*C, EV'*X + Y = 0; the solution is -X.
            let mut scale = 1.0;
            if n > 0 {
                let e = -Mat::<f64>::identity(n, n);
                scale = dtgsyl(av.as_ref(), a, x.as_mut(), ev.as_ref(), e.as_ref(), f.as_mut()).map_err(fail2)?;
            }
            mm(res.cs.as_mut(), Accum::Add, bv.as_ref().transpose(), x.as_ref(), -1.0 / scale);
        }
    } else {
        // AV*X - Y*A = -scale*BV*C, EV*X - Y = 0.
        mm(x.as_mut(), Accum::Replace, bv.as_ref(), c, -1.0);
        let mut scale = 1.0;
        if n > 0 {
            let e = Mat::<f64>::identity(n, n);
            scale = dtgsyl(av.as_ref(), a, x.as_mut(), ev.as_ref(), e.as_ref(), f.as_mut()).map_err(fail2)?;
        }
        mm(res.cs.as_mut(), Accum::Add, cv.as_ref(), x.as_ref(), 1.0 / scale);
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn g() -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
        (
            mat![[-1.0, 2.0], [-3.0, -1.0]],
            mat![[1.0], [2.0]],
            mat![[1.0, 0.5]],
            mat![[0.5]],
        )
    }

    /// Check CS against the Sylvester definition using the untransformed V.
    #[test]
    fn v_identity_matches_general() {
        let (a, b, c, d) = g();
        let av0 = mat![[2.0, 1.0], [0.5, 3.0]];
        let bv0 = mat![[1.0], [0.0]];
        let cv0 = mat![[0.3, -1.0]];
        let dv = mat![[2.0]];
        let (mut av, mut bv, mut cv) = (av0.clone(), bv0.clone(), cv0.clone());
        let r1 = ab09jv(ProjJob::V, Dico::Continuous, EvForm::Identity, true, a.as_ref(), b.as_ref(),
            c.as_ref(), d.as_ref(), av.as_mut(), None, bv.as_mut(), cv.as_mut(), dv.as_ref()).unwrap();
        let (mut av, mut bv, mut cv) = (av0.clone(), bv0.clone(), cv0.clone());
        let mut ev = mat![[1.0, 0.0], [0.0, 1.0]];
        let r2 = ab09jv(ProjJob::V, Dico::Continuous, EvForm::General, true, a.as_ref(), b.as_ref(),
            c.as_ref(), d.as_ref(), av.as_mut(), Some(ev.as_mut()), bv.as_mut(), cv.as_mut(), dv.as_ref()).unwrap();
        // Direct: AV*X - X*A + BV*C = 0, solved by Kronecker.
        let k = Mat::<f64>::from_fn(4, 4, |r, s| {
            let (i, j, ii, jj) = (r % 2, r / 2, s % 2, s / 2);
            (if j == jj { av0[(i, ii)] } else { 0.0 }) - (if i == ii { a[(jj, j)] } else { 0.0 })
        });
        let bc = &bv0 * &c;
        let rhs = Mat::<f64>::from_fn(4, 1, |r, _| -bc[(r % 2, r / 2)]);
        use faer::linalg::solvers::Solve;
        let xv = k.partial_piv_lu().solve(&rhs);
        let x = Mat::<f64>::from_fn(2, 2, |i, j| xv[(i + 2 * j, 0)]);
        let cs = &dv * &c + &cv0 * &x;
        assert!((&r1.cs - &cs).norm_max() < 1e-12);
        assert!((&r2.cs - &cs).norm_max() < 1e-12);
        assert!((r1.ds[(0, 0)] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn conj_identity_matches_general() {
        let (a, b, c, d) = g();
        for dico in [Dico::Continuous, Dico::Discrete] {
            let av0 = if dico == Dico::Discrete { mat![[0.2, 0.1], [-0.3, 0.4]] } else { mat![[-2.0, 1.0], [-0.5, -3.0]] };
            let (a, b) = if dico == Dico::Discrete { (mat![[0.5, 0.2], [-0.1, 0.5]], b.clone()) } else { (a.clone(), b.clone()) };
            let bv0 = mat![[1.0], [0.5]];
            let cv0 = mat![[0.3, -1.0]];
            let dv = mat![[2.0]];
            let (mut av, mut bv, mut cv) = (av0.clone(), bv0.clone(), cv0.clone());
            let r1 = ab09jv(ProjJob::ConjV, dico, EvForm::Identity, true, a.as_ref(), b.as_ref(),
                c.as_ref(), d.as_ref(), av.as_mut(), None, bv.as_mut(), cv.as_mut(), dv.as_ref()).unwrap();
            let (mut av, mut bv, mut cv) = (av0.clone(), bv0.clone(), cv0.clone());
            let mut ev = mat![[1.0, 0.0], [0.0, 1.0]];
            let r2 = ab09jv(ProjJob::ConjV, dico, EvForm::General, true, a.as_ref(), b.as_ref(),
                c.as_ref(), d.as_ref(), av.as_mut(), Some(ev.as_mut()), bv.as_mut(), cv.as_mut(), dv.as_ref()).unwrap();
            assert!((&r1.cs - &r2.cs).norm_max() < 1e-12, "{dico:?}");
            assert!((&r1.ds - &r2.ds).norm_max() < 1e-12, "{dico:?}");
        }
    }

    #[test]
    fn stability_check_fails() {
        let (a, b, c, d) = g();
        let mut av = mat![[-1.0]];
        let mut bv = mat![[1.0]];
        let mut cv = mat![[1.0]];
        let dv = mat![[1.0]];
        let r = ab09jv(ProjJob::V, Dico::Continuous, EvForm::Identity, true, a.as_ref(), b.as_ref(),
            c.as_ref(), d.as_ref(), av.as_mut(), None, bv.as_mut(), cv.as_mut(), dv.as_ref());
        assert!(matches!(r, Err(Error::Computation { info: 4, .. })));
    }
}
