//! AB09JW: stable projection of G*W or G*conj(W) for a descriptor weight W
//! (SSS-AB09JW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::ab09jx::{ab09jx, EvType, Stdom};
use crate::a::ab09::ab09kx::{trsyl_nt, KxJob};
use crate::error::{Error, Result};
use crate::la::dgges::dgges;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dtgsyl::dtgsyl;
use crate::la::dtrsyl::dtrsyl;
use crate::s::sb04::sb04py;
use crate::t::tb01::tb01wd;
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

fn fail(e: Error, info: i32, reason: &'static str) -> Error {
    match e {
        Error::Computation { .. } => Error::Computation { info, reason },
        other => other,
    }
}

/// Purpose: AB09JW computes `(A, BS, C, DS)` of the stable projection of
/// `G*W` (job Normal) or `G*conj(W)` (job Conjugate), where
/// `G = (A, B, C, D)` has `A` (N x N) in real Schur form and stable, and
/// `W = (AW - lambda*EW, BW, CW, DW)` (NW states). `ew = None` means EW = I
/// (JOBEW = 'I'). For Normal, W is M-input/MW-output: BW is NW x MW, CW is
/// M x NW, DW is M x MW; for Conjugate, W is MW x M: BW NW x M, CW MW x NW,
/// DW MW x M. `b` (N x M) and `d` (P x M) are replaced by BS (N x MW) and
/// DS (P x MW). AW, EW, BW, CW are left transformed to (generalized) Schur
/// coordinates. `stbchk` requests the (anti)stability check of W.
/// Constraints: INFO = 1: Schur/QZ reduction failed; 2: generalized
/// Sylvester solve failed; 3: Sylvester solve failed; 4: W is not
/// (anti)stable as required.
/// Reference: Req: SSS-AB09JW, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09jw(
    job: KxJob,
    dico: Dico,
    stbchk: bool,
    a: MatRef<'_, f64>,
    b: &mut Mat<f64>,
    c: MatRef<'_, f64>,
    d: &mut Mat<f64>,
    mut aw: MatMut<'_, f64>,
    ew: Option<MatMut<'_, f64>>,
    mut bw: MatMut<'_, f64>,
    mut cw: MatMut<'_, f64>,
    dw: MatRef<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let (m, p, nw) = (b.ncols(), c.nrows(), aw.nrows());
    let conjs = job == KxJob::Conjugate;
    let discr = dico == Dico::Discrete;
    let mw = if conjs { dw.nrows() } else { dw.ncols() };
    if a.ncols() != n || b.nrows() != n || c.ncols() != n || d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("A/B/C/D"));
    }
    if aw.ncols() != nw || bw.nrows() != nw || cw.ncols() != nw {
        return Err(Error::IllegalArgument("AW/BW/CW"));
    }
    let ok = if conjs {
        bw.ncols() == m && cw.nrows() == mw && dw.ncols() == m
    } else {
        bw.ncols() == mw && cw.nrows() == m && dw.nrows() == m
    };
    if !ok {
        return Err(Error::IllegalArgument("BW/CW/DW"));
    }
    if let Some(e) = &ew {
        if e.nrows() != nw || e.ncols() != nw {
            return Err(Error::IllegalArgument("EW"));
        }
    }
    if m == 0 {
        *b = Mat::zeros(n, mw);
        *d = Mat::zeros(p, mw);
        return Ok(());
    }
    let mut alpha = if discr { 1.0 } else { 0.0 };
    let mut tolinf = dlamch(Mach::Precision);
    let stdom = if conjs { Stdom::Stable } else { Stdom::Unstable };
    // DW applied from the right: D*DW' (Conjugate) or D*DW (Normal).
    let dwr = if conjs { dw.transpose() } else { dw };
    let check = |evtype, er: &[f64], ei: &[f64], ed: Option<&[f64]>, alpha, tolinf| {
        if stbchk {
            ab09jx(dico, stdom, evtype, alpha, er, ei, ed, tolinf)
                .map_err(|_| Error::Computation { info: 4, reason: "weight is not (anti)stable" })
        } else {
            Ok(())
        }
    };
    match ew {
        None => {
            if nw > 0 {
                let mut u = Mat::<f64>::zeros(nw, nw);
                let (mut wr, mut wi) = (vec![0.0; nw], vec![0.0; nw]);
                tb01wd(aw.as_mut(), bw.as_mut(), cw.as_mut(), u.as_mut(), &mut wr, &mut wi)
                    .map_err(|e| fail(e, 1, "reduction to real Schur form failed"))?;
                alpha += if conjs { tolinf.sqrt() } else { -tolinf.sqrt() };
                check(EvType::Standard, &wr, &wi, None, alpha, tolinf)?;
            }
            let (aw, bw, cw) = (aw.as_ref(), bw.as_ref(), cw.as_ref());
            let fail3 = |e| fail(e, 3, "Sylvester equation failed");
            if conjs {
                let mut y = bw * b.transpose() * -1.0;
                let scale = if discr {
                    let r = sb04py(Trans::No, Trans::Yes, -1, aw, a, y.as_mut()).map_err(fail3)?;
                    if r.perturbed {
                        return Err(Error::Computation { info: 3, reason: "Sylvester equation failed" });
                    }
                    r.scale
                } else if n > 0 {
                    trsyl_nt(1, aw, a, y.as_mut()).map_err(fail3)?
                } else {
                    1.0
                };
                let t = y.transpose() * cw.transpose() * (1.0 / scale);
                if discr {
                    *b = &*b * dwr + a * &t;
                    *d = &*d * dwr + c * &t;
                } else {
                    *b = &*b * dwr + &t;
                    *d = &*d * dwr;
                }
            } else {
                let mut y = &*b * cw;
                let mut scale = 1.0;
                if n > 0 {
                    let r = dtrsyl(-1, a, aw, y.as_mut());
                    if r.perturbed {
                        return Err(Error::Computation { info: 3, reason: "Sylvester equation failed" });
                    }
                    scale = r.scale;
                }
                *b = &*b * dwr + &y * bw * (1.0 / scale);
                *d = &*d * dwr;
            }
        }
        Some(mut ew) => {
            if nw > 0 {
                tolinf *= (0..nw).map(|j| (0..nw).map(|i| ew[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
                let qzfail = |e| fail(e, 1, "QZ reduction failed");
                if conjs {
                    alpha += tolinf.sqrt();
                    let awt = aw.as_ref().transpose().to_owned();
                    aw.copy_from(&awt);
                    let ewt = ew.as_ref().transpose().to_owned();
                    ew.copy_from(&ewt);
                    let (g, evtype) = if discr {
                        (dgges(ew.as_mut(), aw.as_mut()).map_err(qzfail)?, EvType::Reciprocal)
                    } else {
                        (dgges(aw.as_mut(), ew.as_mut()).map_err(qzfail)?, EvType::Generalized)
                    };
                    check(evtype, &g.alphar, &g.alphai, Some(&g.beta), alpha, tolinf)?;
                    let nb = g.z.transpose() * bw.as_ref();
                    bw.copy_from(&nb);
                    let nc = cw.as_ref() * &g.q;
                    cw.copy_from(&nc);
                } else {
                    alpha -= tolinf.sqrt();
                    let g = dgges(aw.as_mut(), ew.as_mut()).map_err(qzfail)?;
                    check(EvType::Generalized, &g.alphar, &g.alphai, Some(&g.beta), alpha, tolinf)?;
                    let nb = g.q.transpose() * bw.as_ref();
                    bw.copy_from(&nb);
                    let nc = cw.as_ref() * &g.z;
                    cw.copy_from(&nc);
                }
            }
            let (aw, ew, bw, cw) = (aw.as_ref(), ew.as_ref(), bw.as_ref(), cw.as_ref());
            let mut f = Mat::<f64>::zeros(n, nw);
            let mut rc = if conjs { &*b * bw.transpose() } else { &*b * cw };
            let mut scale = 1.0;
            if n > 0 {
                let sgn = if conjs && !discr { -1.0 } else { 1.0 };
                let dd = Mat::<f64>::identity(n, n) * sgn;
                let (bb, ee) = if conjs && discr { (ew, aw) } else { (aw, ew) };
                scale = dtgsyl(a, bb, rc.as_mut(), dd.as_ref(), ee, f.as_mut())
                    .map_err(|e| fail(e, 2, "generalized Sylvester equation failed"))?;
            }
            if conjs {
                if discr {
                    let t = &f * cw.transpose() * (-1.0 / scale);
                    *b = &*b * dwr + a * &t;
                    *d = &*d * dwr + c * &t;
                } else {
                    *b = &*b * dwr + &f * cw.transpose() * (1.0 / scale);
                    *d = &*d * dwr;
                }
            } else {
                *b = &*b * dwr + &f * bw * (1.0 / scale);
                *d = &*d * dwr;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::Solve;
    use faer::mat;

    fn tf(a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>, s: f64) -> f64 {
        let n = a.nrows();
        let si = Mat::<f64>::identity(n, n) * s - a;
        (c * si.full_piv_lu().solve(b) + d)[(0, 0)]
    }

    fn run(job: KxJob, dico: Dico, w: (f64, Option<f64>, f64, f64, f64)) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let a = mat![[-1.0]];
        let c = mat![[1.0]];
        let mut b = mat![[1.0]];
        let mut d = mat![[0.0]];
        let (mut aw, mut bw, mut cw, dw) = (mat![[w.0]], mat![[w.2]], mat![[w.3]], mat![[w.4]]);
        let mut ewm = mat![[w.1.unwrap_or(1.0)]];
        let ew = w.1.map(|_| ewm.as_mut());
        ab09jw(job, dico, true, a.as_ref(), &mut b, c.as_ref(), &mut d, aw.as_mut(), ew, bw.as_mut(), cw.as_mut(), dw.as_ref())
            .unwrap();
        (a, b, d)
    }

    #[test]
    fn continuous_normal_projection() {
        // W = 1 + 5/(s-2): stable part of G*W is (-2/3)/(s+1).
        for w in [(2.0, None, 1.0, 5.0, 1.0), (4.0, Some(2.0), 2.0, 5.0, 1.0)] {
            let (a, b, d) = run(KxJob::Normal, Dico::Continuous, w);
            let g = tf(a.as_ref(), b.as_ref(), mat![[1.0]].as_ref(), d.as_ref(), 0.5);
            assert!((g - (-2.0 / 3.0) / 1.5).abs() < 1e-13);
        }
    }

    #[test]
    fn continuous_conjugate_projection() {
        // W = 1 + 1/(s+2): stable part of G*W(-s) is (4/3)/(s+1).
        for w in [(-2.0, None, 1.0, 1.0, 1.0), (-6.0, Some(3.0), 1.0, 3.0, 1.0)] {
            let (a, b, d) = run(KxJob::Conjugate, Dico::Continuous, w);
            let g = tf(a.as_ref(), b.as_ref(), mat![[1.0]].as_ref(), d.as_ref(), 0.5);
            assert!((g - (4.0 / 3.0) / 1.5).abs() < 1e-13);
        }
    }

    #[test]
    fn discrete_conjugate_identity_and_general_ew_agree() {
        let (_, b1, d1) = run(KxJob::Conjugate, Dico::Discrete, (0.5, None, 1.0, 1.0, 1.0));
        let (_, b2, d2) = run(KxJob::Conjugate, Dico::Discrete, (1.0, Some(2.0), 2.0, 1.0, 1.0));
        assert!((&b1 - &b2).norm_max() < 1e-13 && (&d1 - &d2).norm_max() < 1e-13);
    }

    #[test]
    fn unstable_weight_fails_check() {
        let a = mat![[-1.0]];
        let c = mat![[1.0]];
        let (mut b, mut d) = (mat![[1.0]], mat![[0.0]]);
        let (mut aw, mut bw, mut cw, dw) = (mat![[-2.0]], mat![[1.0]], mat![[1.0]], mat![[1.0]]);
        let r = ab09jw(KxJob::Normal, Dico::Continuous, true, a.as_ref(), &mut b, c.as_ref(), &mut d, aw.as_mut(), None,
            bw.as_mut(), cw.as_mut(), dw.as_ref());
        assert!(matches!(r, Err(Error::Computation { info: 4, .. })));
    }
}
