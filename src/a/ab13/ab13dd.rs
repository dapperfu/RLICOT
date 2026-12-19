//! AB13DD: L-infinity norm of a continuous- or discrete-time (descriptor) system (SSS-AB13DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab13::{ab13dx, Ab13dxJobd, Ab13dxJobe};
use crate::error::{Error, Result};
use crate::la::aux::{EPS, SAFE_MIN};
use crate::la::dgehrd::dgehrd;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgesvd::dgesvd_full;
use crate::la::dgges::dgges;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlapy2::dlapy2;
use crate::la::dormhr::dormhr;
use crate::la::dorgqr::dorgqr;
use crate::la::dtrcon::dtrcon;
use crate::m::mb03::{mb03sd, Jobscl};
use crate::m::mb04::{mb04zd, Compu};
use crate::t::tb01::tb01id;
use crate::t::tg01::{tg01ad, tg01bd, EForm, OrthAccum};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Col, Mat, MatRef};

/// Descriptor matrix kind (Fortran JOBE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab13ddJobe {
    /// 'G': E is a general square matrix.
    General,
    /// 'I': E is the identity; `e` is not referenced.
    Identity,
}

/// Feedthrough kind (Fortran JOBD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab13ddJobd {
    /// 'D': D is present.
    D,
    /// 'Z': D is zero; `d` is not referenced.
    Zero,
}

/// Result of [`ab13dd`]: `(value, flag)` pairs coded as in the Fortran
/// FPEAK/GPEAK: flag 0 means infinite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ab13dd {
    /// Peak frequency `[omega, 1]`, or `[1, 0]` for infinite frequency.
    pub fpeak: [f64; 2],
    /// Peak gain `[gamma, 1]`, or `[1, 0]` for an infinite norm.
    pub gpeak: [f64; 2],
}

const MAXIT: usize = 10;

fn done(f0: f64, f1: f64, g0: f64, g1: f64) -> Result<Ab13dd> {
    Ok(Ab13dd { fpeak: [f0, f1], gpeak: [g0, g1] })
}

/// Gain at one frequency: `Ok(Some(g))`, `Ok(None)` if the pencil is singular there (infinite gain).
#[allow(clippy::too_many_arguments)]
fn gain(dico: Dico, fulle: bool, withd: bool, n: usize, omega: f64, a: MatRef<'_, f64>, e: MatRef<'_, f64>,
        b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>) -> Result<Option<f64>> {
    let je = if fulle { Ab13dxJobe::General } else { Ab13dxJobe::Identity };
    let jd = if withd { Ab13dxJobd::D } else { Ab13dxJobd::Zero };
    match ab13dx(dico, je, jd, omega, a, fulle.then_some(e), b, c, withd.then_some(d)) {
        Ok(s) => Ok(Some(s[0])),
        Err(Error::Computation { info, .. }) if info >= 1 && (info as usize) <= n => Ok(None),
        Err(Error::Computation { .. }) => Err(Error::Computation { info: 3, reason: "the SVD algorithm did not converge" }),
        Err(err) => Err(err),
    }
}

/// Purpose: L-infinity norm of `G(lambda) = C (lambda E - A)^{-1} B + D` and
/// the frequency where it is attained (Bruinsma-Steinbuch iteration).
/// Rationale: follows the Fortran step by step (D SVD, equilibration,
/// Hessenberg reduction, pole frequencies, Hamiltonian matrix or pencil
/// eigenvalues); the DGGBAL/DGEBAL permutations and the extreme-norm DLASCL
/// scalings are omitted, as they only change round-off. Poles of the
/// standard system come from faer's eigenvalue solver.
/// Assumptions: `a` is N x N, `e` N x N (`jobe = General`, else not
/// referenced), `b` N x M, `c` P x N, `d` P x M (`jobd = D`, else not
/// referenced). `fpeak` is the initial estimate (`[0, 1]` if none) and
/// `0 <= tol < 1`. Inputs are not modified.
/// INFO = 1: E or a built pencil is singular; 2: QR/QZ failure;
/// 3: SVD failure; 4: no convergence in MAXIT iterations.
/// Reference: Req: SSS-AB13DD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab13dd(
    dico: Dico,
    jobe: Ab13ddJobe,
    equil: bool,
    jobd: Ab13ddJobd,
    fpeak: [f64; 2],
    a: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Ab13dd> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let fulle = jobe == Ab13ddJobe::General;
    let withd = jobd == Ab13ddJobd::D;
    let (n2, pm) = (2 * n, p + m);
    let n2pm = n2 + pm;
    let minpm = m.min(p);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if fpeak[0].min(fpeak[1]) < 0.0 {
        return Err(Error::IllegalArgument("FPEAK"));
    }
    if fulle && e.shape() != (n, n) {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if withd && d.shape() != (p, m) {
        return Err(Error::IllegalArgument("D"));
    }
    if !(0.0..1.0).contains(&tol) {
        return Err(Error::IllegalArgument("TOL"));
    }
    if m == 0 || p == 0 {
        return done(0.0, 1.0, 0.0, 1.0);
    }
    let bnorm = dlange(Norm::One, b);
    let cnorm = dlange(Norm::One, c);
    let nodyn = n == 0 || bnorm.min(cnorm) == 0.0;
    let svd_err = || Error::Computation { info: 3, reason: "the SVD algorithm did not converge" };

    // G(infinity) = D; full SVD when the explicit Hamiltonian may be used.
    let mut gammal = 0.0;
    let mut sv: Vec<f64> = Vec::new();
    let (mut bv, mut cu) = (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0));
    if withd {
        let svd = dgesvd_full(d).ok_or_else(svd_err)?;
        sv = svd.s;
        gammal = sv[0];
        if !(fulle || discr || nodyn) {
            bv = b * svd.vt.transpose();
            cu = c.transpose() * &svd.u;
        }
    }
    if nodyn {
        return done(0.0, 1.0, gammal, 1.0);
    }

    let safmax = 1.0 / SAFE_MIN;
    let toler = EPS.sqrt();
    let dz = Mat::<f64>::zeros(p, m);
    let dd = if withd { d } else { dz.as_ref() };

    // Equivalent system (Hessenberg A, triangular E) and its poles.
    let mut ah = a.to_owned();
    let mut bh = b.to_owned();
    let mut ch = c.to_owned();
    let mut eh = Mat::<f64>::identity(n, n);
    let (mut wr, mut wi, mut beta) = (vec![0.0; n], vec![0.0; n], vec![1.0; n]);
    if fulle {
        eh = e.to_owned();
        if dlange(Norm::Max, eh.as_ref()) == 0.0 {
            return Err(Error::Computation { info: 1, reason: "the matrix E is singular" });
        }
        if equil {
            tg01ad(crate::t::tg01::BalanceJob::All, 0.0, ah.as_mut(), eh.as_mut(), bh.as_mut(), ch.as_mut())?;
        }
        let mut dq = Mat::<f64>::zeros(0, 0);
        let mut dzm = Mat::<f64>::zeros(0, 0);
        tg01bd(EForm::General, OrthAccum::None, OrthAccum::None, 0, n, ah.as_mut(), eh.as_mut(), bh.as_mut(),
               ch.as_mut(), dq.as_mut(), dzm.as_mut())?;
        let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, eh.as_ref());
        if rcond <= 10.0 * n as f64 * EPS {
            return Err(Error::Computation { info: 1, reason: "the matrix E is numerically singular" });
        }
        let g = dgges(ah.clone().as_mut(), eh.clone().as_mut())
            .map_err(|_| Error::Computation { info: 2, reason: "the QZ algorithm did not converge" })?;
        wr = g.alphar;
        wi = g.alphai;
        beta = g.beta;
    } else {
        if equil {
            tb01id(crate::t::tb01::BalanceJob::All, 100.0, ah.as_mut(), bh.as_mut(), ch.as_mut())?;
        }
        let tau = dgehrd(0, n, ah.as_mut());
        let tau: Vec<f64> = tau.iter().copied().collect();
        dormhr(Side::Left, Trans::Yes, ah.as_ref(), &tau, bh.as_mut());
        dormhr(Side::Right, Trans::No, ah.as_ref(), &tau, ch.as_mut());
        for j in 0..n {
            for i in j + 2..n {
                ah[(i, j)] = 0.0;
            }
        }
        let ev = ah.eigenvalues().map_err(|_| Error::Computation { info: 2, reason: "the QR algorithm did not converge" })?;
        for (k, z) in ev.iter().enumerate() {
            wr[k] = z.re;
            wi[k] = z.im;
        }
    }

    // Poles on the boundary of the stability domain imply an infinite norm.
    let mut imv = vec![0.0; n];
    let mut iar = vec![0.0; n];
    let mut imin = 0;
    let mut wrmin = safmax;
    let mut bound = EPS * 1000.0;
    if discr {
        gammal = 0.0;
        for i in 0..n {
            let mut tm = dlapy2(wr[i], wi[i]);
            if fulle {
                if beta[i] >= 1.0 || tm < safmax * beta[i] {
                    tm /= beta[i];
                    if tm != 0.0 {
                        wi[i] = (wi[i] / beta[i]).atan2(wr[i] / beta[i]);
                        wr[i] = tm.ln();
                    }
                } else {
                    return Err(Error::Computation { info: 1, reason: "the matrix E is singular" });
                }
            } else if tm != 0.0 {
                wi[i] = wi[i].atan2(wr[i]);
                wr[i] = tm.ln();
            }
            imv[i] = dlapy2(wr[i], wi[i]);
            let t = (1.0 - tm).abs();
            if t < wrmin {
                imin = i;
                wrmin = t;
            }
            iar[i] = wr[i].abs();
        }
    } else {
        let mut wmax: f64 = 0.0;
        for i in 0..n {
            let mut tm = wr[i].abs();
            imv[i] = dlapy2(wr[i], wi[i]);
            if fulle {
                if beta[i] >= 1.0 || tm.max(imv[i]) < safmax * beta[i] {
                    tm /= beta[i];
                    imv[i] /= beta[i];
                } else {
                    return Err(Error::Computation { info: 1, reason: "the matrix E is singular" });
                }
            }
            if tm < wrmin {
                imin = i;
                wrmin = tm;
            }
            iar[i] = tm;
            wmax = wmax.max(imv[i]);
        }
        bound += EPS * wmax;
    }
    if wrmin < bound {
        let f = if fulle { (wi[imin] / if discr { 1.0 } else { beta[imin] }).abs() } else { wi[imin].abs() };
        return if f < safmax { done(f, 1.0, 1.0, 0.0) } else { done(1.0, 0.0, 1.0, 0.0) };
    }

    // Lower bound from w = 0, w = pi, the estimate, and the pole frequencies.
    let (ar, er, br, cr) = (ah.as_ref(), eh.as_ref(), bh.as_ref(), ch.as_ref());
    let mut fp = fpeak;
    let Some(gamma) = gain(dico, fulle, withd, n, 0.0, ar, er, br, cr, dd)? else {
        return done(0.0, 1.0, 1.0, 0.0);
    };
    let (fpeaks, fpeaki) = (fpeak[0], fpeak[1]);
    if gammal < gamma {
        gammal = gamma;
        fp = [0.0, 1.0];
    } else if !discr {
        fp = [1.0, 0.0];
    }
    if gammal == 0.0 {
        return done(0.0, 1.0, 0.0, 1.0);
    }
    let wrap = |w: f64| if discr { w.sin().atan2(w.cos()).abs() } else { w };
    let mut cands = Vec::new();
    if discr {
        cands.push(std::f64::consts::PI);
    }
    if fpeaks.min(fpeaki) != 0.0 {
        cands.push(fpeaks);
    }
    for i in 0..n {
        if wi[i] >= 0.0 && imv[i] > 0.0 {
            let rat = if imv[i] >= 1.0 || iar[i] < safmax * imv[i] { iar[i] / imv[i] } else { 1.0 };
            cands.push(imv[i] * (0.25f64).max(1.0 - 2.0 * rat * rat).sqrt());
        }
    }
    for omega in cands {
        let tm = wrap(omega);
        match gain(dico, fulle, withd, n, omega, ar, er, br, cr, dd)? {
            None => return done(tm, 1.0, 1.0, 0.0),
            Some(g) if gammal < g => {
                gammal = g;
                fp = [tm, 1.0];
            }
            _ => {}
        }
    }

    // Modified gamma iteration.
    let rtol = EPS.powf(0.25);
    for _iter in 0..=MAXIT {
        let gamma = (1.0 + tol) * gammal;
        let mut usepen = fulle || discr;
        if !usepen && withd {
            let rcond = if m != p {
                1.0 - (sv[0] / gamma).powi(2)
            } else if minpm > 1 {
                (gamma * gamma - sv[0] * sv[0]) / (gamma * gamma - sv[p - 1] * sv[p - 1])
            } else {
                gamma * gamma - sv[0] * sv[0]
            };
            usepen = rcond < rtol;
        }
        let nx;
        let (mut er_, mut ei_, mut bt_);
        if usepen {
            nx = n2;
            // [H12; H22] in the leading pm columns of a square work matrix.
            let mut q = Mat::<f64>::zeros(n2pm, n2pm);
            if discr {
                for j in 0..m {
                    for i in 0..n {
                        q[(i, j)] = b[(i, j)] / bnorm;
                    }
                    q[(n2 + j, j)] = 1.0;
                    for i in 0..p {
                        q[(n2 + m + i, j)] = dd[(i, j)] / gamma;
                    }
                }
                for j in 0..p {
                    for i in 0..n {
                        q[(n + i, m + j)] = c[(j, i)] / bnorm;
                    }
                    for i in 0..m {
                        q[(n2 + i, m + j)] = dd[(j, i)] / gamma;
                    }
                    q[(n2 + m + j, m + j)] = 1.0;
                }
            } else {
                for j in 0..p {
                    for i in 0..n {
                        q[(n + i, j)] = c[(j, i)] / bnorm;
                    }
                    q[(n2 + j, j)] = 1.0;
                    for i in 0..m {
                        q[(n2 + p + i, j)] = dd[(j, i)] / gamma;
                    }
                }
                for j in 0..m {
                    for i in 0..n {
                        q[(i, p + j)] = b[(i, j)] / bnorm;
                    }
                    for i in 0..p {
                        q[(n2 + i, p + j)] = dd[(i, j)] / gamma;
                    }
                    q[(n2 + p + j, p + j)] = 1.0;
                }
            }
            let tau = dgeqrf(q.as_mut().subcols_mut(0, pm));
            let tau = Col::<f64>::from_fn(tau.len(), |i| tau[i]);
            dorgqr(q.as_mut(), tau.as_ref());
            let q2 = q.as_ref().subcols(pm, n2);
            let qr = |r0: usize, nr: usize| q2.subrows(r0, nr).transpose();
            let sc = bnorm / gamma;
            let mut pa = Mat::<f64>::zeros(n2, n2);
            let mut pe = Mat::<f64>::zeros(n2, n2);
            let et = e.transpose();
            if discr {
                pa.as_mut().subcols_mut(0, n).copy_from(qr(0, n) * a + sc * (qr(n2 + m, p) * c));
                if fulle {
                    pa.as_mut().subcols_mut(n, n).copy_from(qr(n, n) * et);
                    pe.as_mut().subcols_mut(0, n).copy_from(qr(0, n) * e);
                } else {
                    pa.as_mut().subcols_mut(n, n).copy_from(qr(n, n));
                    pe.as_mut().subcols_mut(0, n).copy_from(qr(0, n));
                }
                pe.as_mut().subcols_mut(n, n).copy_from(qr(n, n) * a.transpose() + sc * (qr(n2, m) * b.transpose()));
            } else {
                pa.as_mut().subcols_mut(0, n).copy_from(qr(0, n) * a + sc * (qr(n2, p) * c));
                pa.as_mut().subcols_mut(n, n).copy_from(-(qr(n, n) * a.transpose()) - sc * (qr(n2 + p, m) * b.transpose()));
                if fulle {
                    pe.as_mut().subcols_mut(0, n).copy_from(qr(0, n) * e);
                    pe.as_mut().subcols_mut(n, n).copy_from(qr(n, n) * et);
                } else {
                    pe.copy_from(qr(0, n2));
                }
            }
            let g = dgges(pa.as_mut(), pe.as_mut())
                .map_err(|_| Error::Computation { info: 2, reason: "the QZ algorithm did not converge" })?;
            er_ = g.alphar;
            ei_ = g.alphai;
            bt_ = g.beta;
        } else {
            nx = n;
            let mut h = a.to_owned();
            let mut qg = Mat::<f64>::zeros(n, n + 1);
            let (ql, gu): (Mat<f64>, Mat<f64>) = if !withd {
                (c.transpose() * c * (-1.0 / gamma), b * b.transpose() * (1.0 / gamma))
            } else {
                let mut isl = vec![1.0 / gamma; m.max(p)];
                for i in 0..minpm {
                    isl[i] = 1.0 / (gamma * gamma - sv[i] * sv[i]).sqrt();
                }
                let scm = Mat::<f64>::from_fn(n, p, |i, j| cu[(i, j)] * isl[j]);
                let sbm = Mat::<f64>::from_fn(n, minpm, |i, j| bv[(i, j)] * sv[j] * isl[j]);
                h += &sbm * scm.as_ref().subcols(0, minpm).transpose();
                let sb2 = Mat::<f64>::from_fn(n, m, |i, j| bv[(i, j)] * isl[j]);
                (&scm * scm.transpose() * (-gamma), &sb2 * sb2.transpose() * gamma)
            };
            for j in 0..n {
                for i in j..n {
                    qg[(i, j)] = ql[(i, j)];
                }
                for i in 0..=j {
                    qg[(i, j + 1)] = gu[(i, j)];
                }
            }
            let mut u = Mat::<f64>::zeros(0, 0);
            mb04zd(Compu::None, h.as_mut(), qg.as_mut(), u.as_mut())?;
            let (r, i) = mb03sd(Jobscl::Scale, h.as_ref(), qg.as_ref())
                .map_err(|_| Error::Computation { info: 2, reason: "the QR algorithm did not converge" })?;
            er_ = r;
            ei_ = i;
            bt_ = vec![1.0; n];
        }

        // Eigenvalues on the boundary of the stability domain.
        let mut wmax: f64 = 0.0;
        let mut modl = vec![0.0; nx];
        for i in 0..nx {
            let mut tm = dlapy2(er_[i], ei_[i]);
            if usepen {
                if bt_[i] >= 1.0 || tm < safmax * bt_[i] {
                    tm /= bt_[i];
                } else {
                    return Err(Error::Computation { info: 1, reason: "the pencil is numerically singular" });
                }
            }
            wmax = wmax.max(tm);
            modl[i] = tm;
        }
        let thr = toler * (100.0 + wmax).sqrt();
        let mut sel = Vec::new();
        for i in 0..nx {
            let tm = if discr {
                (1.0 - modl[i]).abs()
            } else {
                let t = er_[i].abs();
                if usepen {
                    if bt_[i] >= 1.0 || t < safmax * bt_[i] {
                        t / bt_[i]
                    } else {
                        return Err(Error::Computation { info: 1, reason: "the pencil is numerically singular" });
                    }
                } else {
                    t
                }
            };
            if tm <= thr {
                sel.push((er_[i] / bt_[i], ei_[i] / bt_[i]));
            }
        }
        er_.clear();
        ei_.clear();
        bt_.clear();
        if sel.is_empty() {
            return Ok(Ab13dd { fpeak: fp, gpeak: [gammal, 1.0] });
        }
        let mut ws = Vec::new();
        if discr {
            for &(r, i) in &sel {
                ws.push(EPS.max(i.atan2(r)));
            }
        } else {
            let mut j = 0;
            for &(_, i) in &sel {
                if i > EPS {
                    ws.push(i);
                } else if i == EPS {
                    j += 1;
                    if j == 1 {
                        ws.push(EPS);
                    }
                }
            }
        }
        ws.sort_by(|x, y| x.partial_cmp(y).unwrap());
        ws.dedup();
        if ws.len() <= 1 {
            return Ok(Ab13dd { fpeak: fp, gpeak: [gammal, 1.0] });
        }
        let gammas = gammal;
        for k in 0..ws.len() - 1 {
            let omega = if discr { (ws[k] + ws[k + 1]) / 2.0 } else { (ws[k] * ws[k + 1]).sqrt() };
            let tm = wrap(omega);
            match gain(dico, fulle, withd, n, omega, ar, er, br, cr, dd)? {
                None => return done(tm, 1.0, 1.0, 0.0),
                Some(g) if gammal < g => {
                    gammal = g;
                    fp = [tm, 1.0];
                }
                _ => {}
            }
        }
        if gammal < gammas * (1.0 + tol / 10.0) {
            return Ok(Ab13dd { fpeak: fp, gpeak: [gammal, 1.0] });
        }
    }
    Err(Error::Computation { info: 4, reason: "the tolerance is too small and the algorithm did not converge" })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn first_order_continuous() {
        // G(s) = 1/(s+1): norm 1 at w = 0.
        let a = mat![[-1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let z = Mat::<f64>::zeros(1, 1);
        let r = ab13dd(Dico::Continuous, Ab13ddJobe::Identity, false, Ab13ddJobd::Zero, [0.0, 1.0], a.as_ref(),
                       z.as_ref(), b.as_ref(), c.as_ref(), z.as_ref(), 1e-9).unwrap();
        assert!((r.gpeak[0] - 1.0).abs() < 1e-8);
        assert_eq!(r.gpeak[1], 1.0);
        assert!(r.fpeak[0].abs() < 1e-8);
    }

    #[test]
    fn lightly_damped_descriptor_and_discrete() {
        // G(s) = 1/(s^2 + 0.2 s + 1): peak 1/(2 z sqrt(1-z^2)), z = 0.1.
        let a = mat![[0.0, 1.0], [-1.0, -0.2]];
        let b = mat![[0.0], [1.0]];
        let c = mat![[1.0, 0.0]];
        let e = mat![[2.0, 0.0], [0.0, 2.0]];
        let a2 = &a * 2.0;
        let d = Mat::<f64>::zeros(1, 1);
        let exact = 1.0 / (0.2 * (0.99f64).sqrt());
        let r = ab13dd(Dico::Continuous, Ab13ddJobe::General, true, Ab13ddJobd::D, [0.0, 1.0], a2.as_ref(),
                       e.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1e-10).unwrap();
        assert!((2.0 * r.gpeak[0] - exact).abs() < 1e-6 * exact, "{:?}", r);
        assert!((r.fpeak[0] - (0.98f64).sqrt()).abs() < 1e-4);
        // Discrete G(z) = 1/(z - 0.5): peak 2 at w = 0.
        let a = mat![[0.5]];
        let one = mat![[1.0]];
        let r = ab13dd(Dico::Discrete, Ab13ddJobe::Identity, false, Ab13ddJobd::Zero, [0.0, 1.0], a.as_ref(),
                       one.as_ref(), one.as_ref(), one.as_ref(), one.as_ref(), 1e-9).unwrap();
        assert!((r.gpeak[0] - 2.0).abs() < 1e-8);
    }

    #[test]
    fn imaginary_axis_pole_is_infinite() {
        let a = mat![[0.0, 1.0], [-1.0, 0.0]];
        let b = mat![[0.0], [1.0]];
        let c = mat![[1.0, 0.0]];
        let z = Mat::<f64>::zeros(1, 1);
        let r = ab13dd(Dico::Continuous, Ab13ddJobe::Identity, false, Ab13ddJobd::Zero, [0.0, 1.0], a.as_ref(),
                       z.as_ref(), b.as_ref(), c.as_ref(), z.as_ref(), 1e-9).unwrap();
        assert_eq!(r.gpeak, [1.0, 0.0]);
        assert!((r.fpeak[0] - 1.0).abs() < 1e-8);
    }
}
