//! SB16AY: Cholesky factors of frequency-weighted controller-reduction Grammians (SSS-SB16AY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab05::{ab05pd, ab05qd};
use crate::a::ab07::ab07nd;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dsyev::dsyev;
use crate::m::mb01::mb01wd;
use crate::m::mb04::mb04od;
use crate::s::sb03::{sb03od, sb03ou, Sb03mdFact};
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Choice of frequency-weighted Grammian (JOBC / JOBO).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb16ayGrammian {
    /// 'S': standard Enns' method.
    Standard,
    /// 'E': stability enhanced modified Enns' method.
    Enhanced,
}

/// Frequency weighting (WEIGHT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb16ayWeight {
    /// 'N': no weighting.
    None,
    /// 'O': output weighting `V = inv(I-G*K)*G`.
    Output,
    /// 'I': input weighting `W = inv(I-G*K)*G`.
    Input,
    /// 'P': performance weightings `V = inv(I-G*K)*G`, `W = inv(I-G*K)`.
    Performance,
}

/// Results of [`sb16ay`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb16ay {
    /// SCALEC: scaling factor of the controllability Grammian.
    pub scalec: f64,
    /// SCALEO: scaling factor of the observability Grammian.
    pub scaleo: f64,
}

/// SB16AY: upper triangular Cholesky factors `S` (`P = S*S'`) and `R`
/// (`Q = R'*R`) of the frequency-weighted Grammians of the stable part Ac2
/// (trailing `ncs` states) of the controller `K = (ac, bc, cc, dc)` that
/// stabilizes `G = (a, b, c, d)`. `ac = diag(Ac1, Ac2)` is block diagonal in
/// real Schur form. `s` and `r` are NCS-by-NCS; only their upper triangles
/// are written, and nothing is written when `min(NCS, M, P) = 0`.
///
/// Errors (`Computation { info }`): 1 closed loop not well-posed, 2 Schur
/// form of the closed-loop matrix failed, 3 closed loop not stable, 4
/// symmetric eigenproblem failed, 5 Ac2 not stable or not in Schur form.
///
/// Purpose: Grammian factors for frequency-weighted controller reduction (SB16AD).
/// Rationale: Same steps as the Fortran: AB05PD/AB05QD build `Ge`, AB07ND
/// inverts it, SB03OD solves the weighted Lyapunov equations (the second call
/// reuses the Schur form for 'P'), MB04OD merges R12 into R22, and for 'E'
/// MB01WD, DSYEV and SB03OU give the modified factors.
/// Assumptions: DSYEV eigenvector signs may differ from LAPACK; SB03OU only
/// uses `Cbar'Cbar` (`Bbar Bbar'`) and fixes diagonal signs, so factors agree.
/// Constraints: no workspace arguments; the AB07ND RCOND warning and the
/// SB03OD/SB03OU "perturbed" warning are errors, as in the Fortran (IERR != 0).
/// Reference: Req: SSS-SB16AY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb16ay(
    dico: Dico,
    jobc: Sb16ayGrammian,
    jobo: Sb16ayGrammian,
    weight: Sb16ayWeight,
    ncs: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    ac: MatRef<'_, f64>,
    bc: MatRef<'_, f64>,
    cc: MatRef<'_, f64>,
    dc: MatRef<'_, f64>,
    mut s: MatMut<'_, f64>,
    mut r: MatMut<'_, f64>,
) -> Result<Sb16ay> {
    let discr = dico == Dico::Discrete;
    let leftw = weight == Sb16ayWeight::Output;
    let rightw = weight == Sb16ayWeight::Input;
    let perf = weight == Sb16ayWeight::Performance;
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let nc = ac.nrows();
    if ncs > nc {
        return Err(Error::IllegalArgument("NCS"));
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
    if ac.ncols() != nc {
        return Err(Error::IllegalArgument("AC"));
    }
    if bc.nrows() != nc || bc.ncols() != p {
        return Err(Error::IllegalArgument("BC"));
    }
    if cc.nrows() != m || cc.ncols() != nc {
        return Err(Error::IllegalArgument("CC"));
    }
    if dc.nrows() != m || dc.ncols() != p {
        return Err(Error::IllegalArgument("DC"));
    }
    if s.nrows() != ncs || s.ncols() != ncs {
        return Err(Error::IllegalArgument("S"));
    }
    if r.nrows() != ncs || r.ncols() != ncs {
        return Err(Error::IllegalArgument("R"));
    }
    let mut out = Sb16ay { scalec: 1.0, scaleo: 1.0 };
    if ncs.min(m).min(p) == 0 {
        return Ok(out);
    }
    let ncu = nc - ncs;
    let nnc = n + nc;
    let mp = m + p;
    let ac2 = ac.submatrix(ncu, ncu, ncs, ncs);
    let ac2_fail = || Error::Computation { info: 5, reason: "Ac2 not stable or not in real Schur form" };
    let eig_fail = Error::Computation { info: 4, reason: "symmetric eigenproblem failed" };
    let lyap = |ltrans: bool, mut bb: Mat<f64>, u: MatMut<'_, f64>| -> Result<f64> {
        let res = sb03ou(discr, ltrans, ac2, bb.as_mut(), u).map_err(|_| ac2_fail())?;
        if res.perturbed { Err(ac2_fail()) } else { Ok(res.scale) }
    };
    let sb03od_err = |e: Error| match e {
        Error::Computation { info: 6, .. } => Error::Computation { info: 2, reason: "Schur form of the closed-loop matrix failed" },
        Error::Computation { .. } => Error::Computation { info: 3, reason: "closed-loop state matrix not stable" },
        e => e,
    };
    let unstable = Error::Computation { info: 3, reason: "closed-loop state matrix not stable" };

    if !perf {
        if leftw || weight == Sb16ayWeight::None {
            // Ac2*P + P*Ac2' + scalec^2*Bc2*Bc2' = 0 (or the Stein equation).
            out.scalec = lyap(true, bc.subrows(ncu, ncs).to_owned(), s.as_mut())?;
        }
        if rightw || weight == Sb16ayWeight::None {
            // Ac2'*Q + Q*Ac2 + scaleo^2*Cc2'*Cc2 = 0 (or the Stein equation).
            out.scaleo = lyap(false, cc.subcols(ncu, ncs).to_owned(), r.as_mut())?;
        }
        if weight == Sb16ayWeight::None {
            return Ok(out);
        }
    }

    // Build Ge and invert it: Ge^-1 = (wa, wb, wc, wd).
    let (mut wa, mut wb, mut wc, mut wd);
    if leftw {
        // Ge = [K -Im; -Ip G] with the stable part of K leading.
        let zero = Mat::<f64>::zeros(m, p);
        let (ka, kb, kc, kd) = ab05pd(
            1.0,
            ac2,
            bc.subrows(ncu, ncs),
            cc.subcols(ncu, ncs),
            zero.as_ref(),
            ac.submatrix(0, 0, ncu, ncu),
            bc.subrows(0, ncu),
            cc.subcols(0, ncu),
            dc,
        )?;
        (wa, wb, wc, wd) = ab05qd(ka.as_ref(), kb.as_ref(), kc.as_ref(), kd.as_ref(), a, b, c, d)?;
        for i in 0..m {
            wd[(i, p + i)] = -1.0;
        }
        for i in 0..p {
            wd[(m + i, i)] = -1.0;
        }
    } else {
        // Ge = [G -Ip; -Im K].
        (wa, wb, wc, wd) = ab05qd(a, b, c, d, ac, bc, cc, dc)?;
        for i in 0..p {
            wd[(i, m + i)] = -1.0;
        }
        for i in 0..m {
            wd[(p + i, i)] = -1.0;
        }
    }
    let ill_posed = || Error::Computation { info: 1, reason: "closed-loop system not well-posed" };
    let (_rcond, warn) = ab07nd(wa.as_mut(), wb.as_mut(), wc.as_mut(), wd.as_mut()).map_err(|e| match e {
        Error::Computation { .. } => ill_posed(),
        e => e,
    })?;
    if warn {
        return Err(ill_posed());
    }
    // Columns of B and rows of C defining the weight.
    let (bcol, me) = if rightw { (p, m) } else { (0, p) };
    let crow = if perf { m } else { 0 };
    let nncu = n + ncu;
    let mut q = Mat::<f64>::zeros(nnc, nnc);
    let _ = mp;

    if leftw || perf {
        // Ao'*Qo + Qo*Ao + scaleo^2*Co'*Co = 0 (or the Stein equation).
        let res = sb03od(dico, Sb03mdFact::NotFactored, Trans::No, wa.as_mut(), q.as_mut(), wc.as_ref().subrows(crow, p))
            .map_err(sb03od_err)?;
        if res.perturbed {
            return Err(unstable);
        }
        out.scaleo = res.scale;
        let ro = res.u;
        if leftw {
            for j in 0..ncs {
                for i in 0..=j {
                    r[(i, j)] = ro[(i, j)];
                }
            }
        } else {
            // R'*R = R22'*R22 + R12'*R12 (Uplo::Lower is the MB04OD 'Full' case).
            for j in 0..ncs {
                for i in 0..=j {
                    r[(i, j)] = ro[(nncu + i, nncu + j)];
                }
            }
            let mut r12 = ro.as_ref().submatrix(0, nncu, nncu, ncs).to_owned();
            mb04od(Uplo::Lower, r.as_mut(), r12.as_mut(), Mat::<f64>::zeros(ncs, 0).as_mut(), Mat::<f64>::zeros(nncu, 0).as_mut())?;
            for j in 0..ncs {
                if r[(j, j)] < 0.0 {
                    for k in j..ncs {
                        r[(j, k)] = -r[(j, k)];
                    }
                }
            }
        }
    }

    if rightw || perf {
        // Ai*Pi + Pi*Ai' + scalec^2*Bi*Bi' = 0 (or the Stein equation).
        let fact = if rightw { Sb03mdFact::NotFactored } else { Sb03mdFact::Factored };
        let res = sb03od(dico, fact, Trans::Yes, wa.as_mut(), q.as_mut(), wb.as_ref().subcols(bcol, me))
            .map_err(sb03od_err)?;
        if res.perturbed {
            return Err(unstable);
        }
        out.scalec = res.scale;
        for j in 0..ncs {
            for i in 0..=j {
                s[(i, j)] = res.u[(nncu + i, nncu + j)];
            }
        }
    }

    if (leftw || perf) && jobo == Sb16ayGrammian::Enhanced {
        // Y = -Ac2'*(R'*R) - (R'*R)*Ac2 (continuous) or -Ac2'*(R'*R)*Ac2 + R'*R (discrete).
        let t = r.to_owned();
        let mut ah = ac2.to_owned();
        mb01wd(dico, Uplo::Upper, Trans::No, true, -1.0, 0.0, r.as_mut(), ah.as_mut(), t.as_ref())?;
        let (sig, z) = dsyev(r.as_ref()).map_err(|_| eig_fail.clone())?;
        let tol = sig[0].abs().max(sig[ncs - 1].abs()) * EPS;
        r.copy_from(&z);
        let keep: Vec<usize> = (0..ncs).filter(|&j| sig[j] > tol).collect();
        let mut cbar = Mat::<f64>::zeros(keep.len(), ncs);
        for (k, &j) in keep.iter().enumerate() {
            let f = sig[j].sqrt();
            for i in 0..ncs {
                r[(i, j)] *= f;
                cbar[(k, i)] = r[(i, j)];
            }
        }
        out.scaleo *= lyap(false, cbar, r.as_mut())?;
    }

    if (rightw || perf) && jobc == Sb16ayGrammian::Enhanced {
        // X = -Ac2*(S*S') - (S*S')*Ac2' (continuous) or -Ac2*(S*S')*Ac2' + S*S' (discrete).
        let t = s.to_owned();
        let mut ah = ac2.to_owned();
        mb01wd(dico, Uplo::Upper, Trans::Yes, true, -1.0, 0.0, s.as_mut(), ah.as_mut(), t.as_ref())?;
        let (sig, z) = dsyev(s.as_ref()).map_err(|_| eig_fail.clone())?;
        let tol = sig[0].abs().max(sig[ncs - 1].abs()) * EPS;
        s.copy_from(&z);
        let keep: Vec<usize> = (0..ncs).filter(|&j| sig[j] > tol).collect();
        let mut bbar = Mat::<f64>::zeros(ncs, keep.len());
        for (k, &j) in keep.iter().enumerate() {
            let f = sig[j].sqrt();
            for i in 0..ncs {
                s[(i, j)] *= f;
                bbar[(i, k)] = s[(i, j)];
            }
        }
        out.scalec *= lyap(true, bbar, s.as_mut())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn no_weight_matches_lyapunov() {
        let a = mat![[-1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let d = mat![[0.0]];
        let ac = mat![[-2.0]];
        let bc = mat![[1.0]];
        let cc = mat![[2.0]];
        let dc = mat![[0.0]];
        let mut s = Mat::<f64>::zeros(1, 1);
        let mut r = Mat::<f64>::zeros(1, 1);
        let res = sb16ay(Dico::Continuous, Sb16ayGrammian::Standard, Sb16ayGrammian::Standard, Sb16ayWeight::None, 1,
            a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), ac.as_ref(), bc.as_ref(), cc.as_ref(), dc.as_ref(),
            s.as_mut(), r.as_mut()).unwrap();
        // -4P + 1 = 0, -4Q + 4 = 0.
        assert!((s[(0, 0)] * s[(0, 0)] / (res.scalec * res.scalec) - 0.25).abs() < 1e-14);
        assert!((r[(0, 0)] * r[(0, 0)] / (res.scaleo * res.scaleo) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn rejects_ncs_above_nc() {
        let z = Mat::<f64>::zeros(1, 1);
        let mut s = Mat::<f64>::zeros(2, 2);
        let mut r = Mat::<f64>::zeros(2, 2);
        let e = sb16ay(Dico::Continuous, Sb16ayGrammian::Standard, Sb16ayGrammian::Standard, Sb16ayWeight::None, 2,
            z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(),
            s.as_mut(), r.as_mut());
        assert!(matches!(e, Err(Error::IllegalArgument("NCS"))));
    }
}
