//! SB10AD: H-infinity optimal controller by gamma iteration, and closed-loop system (SSS-SB10AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgees::dgees;
use crate::la::dgesvd::dgesvd_values;
use crate::s::sb10::{check_dims, sb10ld, sb10pd, sb10qd, sb10rd};
use faer::{Mat, MatRef};

/// SB10AD JOB: strategy of the gamma iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb10adJob {
    /// JOB = 1: bisection, halving the step each iteration.
    Bisection,
    /// JOB = 2: decrease gamma by max(0.1, GTOL) down to zero.
    Scan,
    /// JOB = 3: bisection, then the scan from the best gamma found.
    Combined,
    /// JOB = 4: suboptimal controller for the given gamma only.
    Suboptimal,
}

/// Controller, closed-loop system and final gamma returned by [`sb10ad`].
#[derive(Debug, Clone)]
pub struct Sb10ad {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-nmeas).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (ncon-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (ncon-by-nmeas).
    pub dk: Mat<f64>,
    /// Closed-loop state matrix AC (2n-by-2n).
    pub ac: Mat<f64>,
    /// Closed-loop input matrix BC (2n-by-(m-ncon)).
    pub bc: Mat<f64>,
    /// Closed-loop output matrix CC ((np-nmeas)-by-2n).
    pub cc: Mat<f64>,
    /// Closed-loop feedthrough DC ((np-nmeas)-by-(m-ncon)).
    pub dc: Mat<f64>,
    /// Gamma of the returned controller (Fortran GAMMA on exit).
    pub gamma: f64,
    /// RCOND(1..4): control and measurement transformations, X- and Y-Riccati equations.
    pub rcond: [f64; 4],
}

fn computation(info: i32, reason: &'static str) -> Error {
    Error::Computation { info, reason }
}

/// Purpose: Port of SLICOT SB10AD: H-infinity optimal controller `K = [AK BK; CK DK]` for
/// the continuous-time plant `P = [A B; C D]`, found by iterating on gamma and testing the
/// closed-loop poles, and the closed-loop system `G = [AC BC; CC DC]`.
/// Rationale: Same SB10PD normalization, D11 singular value bound, gamma update rules,
/// SB10QD/SB10RD/SB10LD calls and DGEES pole test as the Fortran.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m, `m = m1 + ncon`,
/// `np = np1 + nmeas`; `gtol <= 0` means `sqrt(eps)`; the closed loop counts as stable when
/// the largest real part of its poles is below `actol`.
/// Constraints: Errors (Fortran INFO) 1-5 from SB10PD, 6 gamma not above the D11 bound or
/// controller not admissible, 7 X-Riccati, 8 Y-Riccati, 9 `Im2 + Tu*D11HAT*Ty*D22` singular,
/// 10 SVD of a D11 block failed, 11 closed loop singular, 12 no stabilizing controller found.
/// GAMAMN is the max of sigma_max of both D11 blocks, as documented. The Fortran stores the
/// second block (and its DGESVD output) from DWORK(IWD1), which overwrites the first block's
/// sigma_max at DWORK(IWS1) whenever M11 > 0, and it copies the blocks with stride LDD from
/// a copy of D stored with stride NP; this port uses the intended blocks and both values.
/// The scan (JOB = 2, or JOB = 3 after the bisection) ends when `g - max(0.1, GTOL)` does
/// not decrease g, as for g = 1e100 when no gamma was stable; the Fortran loops forever
/// there, and this port then returns INFO 12 (or the stable gamma found, if any).
/// Reference: Req: SSS-SB10AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10ad(
    job: Sb10adJob,
    ncon: usize,
    nmeas: usize,
    gamma: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    gtol: f64,
    actol: f64,
) -> Result<Sb10ad> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if !(gamma >= 0.0) {
        return Err(Error::IllegalArgument("GAMMA"));
    }
    for (ok, name) in [
        (a.ncols() == n, "A"),
        (b.nrows() == n, "B"),
        (c.ncols() == n, "C"),
        (d.nrows() == np && d.ncols() == m, "D"),
    ] {
        if !ok {
            return Err(Error::IllegalArgument(name));
        }
    }
    let mut out = Sb10ad {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np2),
        ck: Mat::zeros(m2, n),
        dk: Mat::zeros(m2, np2),
        ac: Mat::zeros(2 * n, 2 * n),
        bc: Mat::zeros(2 * n, m1),
        cc: Mat::zeros(np1, 2 * n),
        dc: Mat::zeros(np1, m1),
        gamma,
        rcond: [1.0; 4],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let (np11, m11) = (np1 - m2, m1 - np2);
    let gtoll = if gtol <= 0.0 { EPS.sqrt() } else { gtol };
    let mut mode = match job {
        Sb10adJob::Scan => 2,
        _ => 1,
    };

    let (mut bw, mut cw, mut dw) = (b.to_owned(), c.to_owned(), d.to_owned());
    let p = sb10pd(ncon, nmeas, a, bw.as_mut(), cw.as_mut(), dw.as_mut(), -1.0)?;
    out.rcond[0] = p.rcond[0];
    out.rcond[1] = p.rcond[1];
    let (bw, cw, dw) = (bw.as_ref(), cw.as_ref(), dw.as_ref());

    // GAMMA must exceed max(sigma[D1111, D1112], sigma[D1111', D1121']).
    let svd_fail = || computation(10, "the SVD of a D11 block did not converge");
    let smax = |r: usize, k: usize| -> Result<f64> {
        if r == 0 || k == 0 {
            return Ok(0.0);
        }
        Ok(dgesvd_values(dw.submatrix(0, 0, r, k)).ok_or_else(svd_fail)?[0])
    };
    let s1 = smax(np11, m1);
    let s2 = smax(np1, m11);
    let gamamn = s1?.max(s2?);
    let not_admissible = || computation(6, "the controller is not admissible (gamma too small)");
    if gamma <= gamamn {
        return Err(not_admissible());
    }

    // One trial of the iteration: controller, closed loop, and its largest pole real part.
    let trial = |g: f64| -> Option<f64> {
        let q = sb10qd(ncon, nmeas, g, a, bw, cw, dw).ok()?;
        let r = sb10rd(ncon, nmeas, g, a, bw, cw, dw, q.f.as_ref(), q.h.as_ref(), p.tu.as_ref(), p.ty.as_ref(), q.x.as_ref(), q.y.as_ref())
            .ok()?;
        let (mut ac, _, _, _) = sb10ld(ncon, nmeas, a, b, c, d, r.ak.as_ref(), r.bk.as_ref(), r.ck.as_ref(), r.dk.as_ref()).ok()?;
        let mut vs = Mat::<f64>::zeros(2 * n, 2 * n);
        let (mut wr, mut wi) = (vec![0.0; 2 * n], vec![0.0; 2 * n]);
        dgees(ac.as_mut(), vs.as_mut(), &mut wr, &mut wi).ok()?;
        Some(wr.iter().fold(-1000.0_f64, |s, &x| s.max(x)))
    };

    let mut g = gamma;
    let mut stepg = gamma - gamamn;
    let mut gamabs = gamma;
    let gamamx = gamma;
    let mut found = false;
    loop {
        stepg /= 2.0;
        let stable = matches!(trial(g), Some(mineac) if mineac < actol);
        if mode == 1 {
            if stable {
                gamabs = g;
                g -= stepg;
                found = true;
            } else {
                g = (g + stepg).min(gamamx);
            }
        } else {
            if stable {
                gamabs = g;
                found = true;
            }
            // Rationale: at large g the step is below one ulp and the Fortran scan never ends.
            // Reference: Req: SSS-SB10AD
            let next = g - 0.1_f64.max(gtoll);
            if !(next < g) {
                break;
            }
            g = next;
        }
        if mode == 1 && job == Sb10adJob::Combined && 2.0 * stepg < gtoll {
            mode = 2;
            g = gamabs;
        }
        let more = job != Sb10adJob::Suboptimal && ((mode == 1 && 2.0 * stepg >= gtoll) || (mode == 2 && g > 0.0));
        if !more {
            break;
        }
    }
    if !found {
        return Err(computation(12, "no stabilizing controller was found"));
    }

    // Final controller for GAMABS.
    let g = gamabs;
    out.gamma = g;
    let q = sb10qd(ncon, nmeas, g, a, bw, cw, dw).map_err(|e| match e {
        Error::Computation { info: 1, .. } => not_admissible(),
        Error::Computation { info: 2, .. } => computation(7, "the X-Riccati equation was not solved successfully"),
        Error::Computation { .. } => computation(8, "the Y-Riccati equation was not solved successfully"),
        other => other,
    })?;
    out.rcond[2] = q.xycond[0];
    out.rcond[3] = q.xycond[1];
    let r = sb10rd(ncon, nmeas, g, a, bw, cw, dw, q.f.as_ref(), q.h.as_ref(), p.tu.as_ref(), p.ty.as_ref(), q.x.as_ref(), q.y.as_ref())
        .map_err(|e| match e {
            Error::Computation { info: 1, .. } => not_admissible(),
            Error::Computation { .. } => computation(9, "Im2 + Tu*D11HAT*Ty*D22 is singular"),
            other => other,
        })?;
    let (ac, bc, cc, dc) = sb10ld(ncon, nmeas, a, b, c, d, r.ak.as_ref(), r.bk.as_ref(), r.ck.as_ref(), r.dk.as_ref()).map_err(|e| match e {
        Error::Computation { .. } => computation(11, "the closed-loop system is singular"),
        other => other,
    })?;
    out.ak = r.ak;
    out.bk = r.bk;
    out.ck = r.ck;
    out.dk = r.dk;
    (out.ac, out.bc, out.cc, out.dc) = (ac, bc, cc, dc);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn no_stabilizing_controller_returns_info_12() {
        // Unstable A with B2 = 0: the rank tests pass but no gamma stabilizes, so
        // GAMABS stays at 1e100, where the scan step 0.1 does not change gamma.
        let a = mat![[1.0]];
        let b = mat![[1.0, 0.0]];
        let c = mat![[1.0], [0.0]];
        let d = mat![[0.0, 1.0], [1.0, 0.0]];
        for job in [Sb10adJob::Combined, Sb10adJob::Scan] {
            let e = sb10ad(job, 1, 1, 1e100, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.0, 0.0).unwrap_err();
            assert!(matches!(e, Error::Computation { info: 12, .. }), "{job:?}: {e:?}");
        }
    }
}
