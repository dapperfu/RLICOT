//! AB09IY: Cholesky factors of frequency-weighted Grammians (SSS-AB09IY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dsyev::dsyev;
use crate::la::level3::dgemm;
use crate::m::mb01::mb01wd;
use crate::m::mb04::{mb04nd, mb04od};
use crate::s::sb03::sb03ou;
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Choice of frequency-weighted Grammian (JOBC / JOBO).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09iyGrammian {
    /// 'S': standard combination method.
    Standard,
    /// 'E': stability enhanced modified combination method.
    Enhanced,
}

/// Frequency weighting used (WEIGHT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09iyWeight {
    /// 'N': no weighting.
    None,
    /// 'L': left weighting V only.
    Left,
    /// 'R': right weighting W only.
    Right,
    /// 'B': both weightings.
    Both,
}

/// Results of [`ab09iy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ab09iy {
    /// SCALEC: scaling factor of the controllability Grammian.
    pub scalec: f64,
    /// SCALEO: scaling factor of the observability Grammian.
    pub scaleo: f64,
}

/// A weighting system `(A, B, C, D)` in real Schur form.
#[derive(Debug, Clone, Copy)]
pub struct Ab09iySys<'a> {
    pub a: MatRef<'a, f64>,
    pub b: MatRef<'a, f64>,
    pub c: MatRef<'a, f64>,
    pub d: MatRef<'a, f64>,
}

/// AB09IY: upper triangular Cholesky factors `S` (`P = S*S'`) and `R`
/// (`Q = R'*R`) of the frequency-weighted controllability and observability
/// Grammians of `G = (A, B, C, 0)` with left weight `V = v` (NV states, PV
/// outputs, P inputs) and right weight `W = w` (NW states, M outputs, MW
/// inputs). `a`, `v.a`, `w.a` are stable and in real Schur form. The weights
/// are read only when `weight` selects them. Only the upper triangles of `s`
/// and `r` are meaningful; when `min(N, M, P) = 0` they are not set.
///
/// Errors (`Computation { info }`): 1 A and/or AV unstable or not in Schur form,
/// 2 A and/or AW unstable or not in Schur form, 3 eigenvalue computation failed.
///
/// Purpose: Grammian factors for the frequency-weighted B&T/SPA reduction (AB09ID).
/// Rationale: Same steps as the Fortran: SB03OU on the extended systems, MB04OD/MB04ND
/// to merge the scaled off-diagonal blocks, and for 'E' MB01WD, DSYEV and SB03OU.
/// Assumptions: DSYEV eigenvector signs may differ from LAPACK; SB03OU only uses
/// `Cbar'Cbar` (`Bbar Bbar'`) and fixes diagonal signs, so the factors agree.
/// Constraints: when no eigenvalue exceeds the tolerance, SB03OU returns at once
/// and `r` (`s`) keeps the scaled eigenvectors, as in the Fortran.
/// Reference: Req: SSS-AB09IY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09iy(
    dico: Dico,
    jobc: Ab09iyGrammian,
    jobo: Ab09iyGrammian,
    weight: Ab09iyWeight,
    alphac: f64,
    alphao: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    v: Ab09iySys<'_>,
    w: Ab09iySys<'_>,
    mut s: MatMut<'_, f64>,
    mut r: MatMut<'_, f64>,
) -> Result<Ab09iy> {
    let discr = dico == Dico::Discrete;
    let leftw = matches!(weight, Ab09iyWeight::Left | Ab09iyWeight::Both);
    let rightw = matches!(weight, Ab09iyWeight::Right | Ab09iyWeight::Both);
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if alphac.abs() > 1.0 {
        return Err(Error::IllegalArgument("ALPHAC"));
    }
    if alphao.abs() > 1.0 {
        return Err(Error::IllegalArgument("ALPHAO"));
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
    let (nv, pv) = (v.a.nrows(), v.c.nrows());
    if leftw {
        if v.a.ncols() != nv {
            return Err(Error::IllegalArgument("AV"));
        }
        if v.b.nrows() != nv || v.b.ncols() != p {
            return Err(Error::IllegalArgument("BV"));
        }
        if v.c.ncols() != nv {
            return Err(Error::IllegalArgument("CV"));
        }
        if v.d.nrows() != pv || v.d.ncols() != p {
            return Err(Error::IllegalArgument("DV"));
        }
    }
    let (nw, mw) = (w.a.nrows(), w.b.ncols());
    if rightw {
        if w.a.ncols() != nw {
            return Err(Error::IllegalArgument("AW"));
        }
        if w.b.nrows() != nw {
            return Err(Error::IllegalArgument("BW"));
        }
        if w.c.nrows() != m || w.c.ncols() != nw {
            return Err(Error::IllegalArgument("CW"));
        }
        if w.d.nrows() != m || w.d.ncols() != mw {
            return Err(Error::IllegalArgument("DW"));
        }
    }
    if s.nrows() != n || s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if r.nrows() != n || r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    let mut out = Ab09iy { scalec: 1.0, scaleo: 1.0 };
    if n.min(m).min(p) == 0 {
        return Ok(out);
    }
    let fail = |info: i32| Error::Computation { info, reason: "state matrix not stable or not in real Schur form" };
    let eig_fail = Error::Computation { info: 3, reason: "eigenvalue computation failed" };
    let lyap = |ltrans: bool, a: MatRef<'_, f64>, mut b: Mat<f64>, u: MatMut<'_, f64>, info: i32| -> Result<f64> {
        let res = sb03ou(discr, ltrans, a, b.as_mut(), u).map_err(|_| fail(info))?;
        if res.perturbed { Err(fail(info)) } else { Ok(res.scale) }
    };

    if leftw && pv > 0 {
        // Ao = [Av Bv*C; 0 A], Co = [Cv Dv*C].
        let nnv = n + nv;
        let mut ao = Mat::<f64>::zeros(nnv, nnv);
        ao.as_mut().submatrix_mut(0, 0, nv, nv).copy_from(v.a);
        dgemm(Trans::No, Trans::No, 1.0, v.b, c, 0.0, ao.as_mut().submatrix_mut(0, nv, nv, n));
        ao.as_mut().submatrix_mut(nv, nv, n, n).copy_from(a);
        let mut co = Mat::<f64>::zeros(pv, nnv);
        co.as_mut().submatrix_mut(0, 0, pv, nv).copy_from(v.c);
        dgemm(Trans::No, Trans::No, 1.0, v.d, c, 0.0, co.as_mut().submatrix_mut(0, nv, pv, n));
        let mut ro = Mat::<f64>::zeros(nnv, nnv);
        out.scaleo = lyap(false, ao.as_ref(), co, ro.as_mut(), 1)?;
        // R'*R = R22'*R22 + (1-alphao^2)*R12'*R12.
        for j in 0..n {
            for i in 0..=j {
                r[(i, j)] = ro[(nv + i, nv + j)];
            }
        }
        let mut r12 = ro.as_ref().submatrix(0, nv, nv, n).to_owned();
        if alphao != 0.0 {
            let t = (1.0 - alphao * alphao).sqrt();
            r12 *= faer::Scale(t);
        }
        // Uplo::Lower is the MB04OD/MB04ND full (UPLO = 'F') case.
        if alphao < 1.0 && nv > 0 {
            mb04od(Uplo::Lower, r.as_mut(), r12.as_mut(), Mat::<f64>::zeros(n, 0).as_mut(), Mat::<f64>::zeros(nv, 0).as_mut())?;
            let d: Vec<f64> = (0..n).map(|j| r[(j, j)]).collect();
            for j in 0..n {
                for i in 0..=j {
                    if d[i] < 0.0 {
                        r[(i, j)] = -r[(i, j)];
                    }
                }
            }
        }
        if jobo == Ab09iyGrammian::Enhanced && alphao < 1.0 {
            // Y = -A'*(R'*R) - (R'*R)*A (continuous) or -A'*(R'*R)*A + R'*R (discrete).
            let t = r.to_owned();
            let mut ah = a.to_owned();
            mb01wd(dico, Uplo::Upper, Trans::No, true, -1.0, 0.0, r.as_mut(), ah.as_mut(), t.as_ref())?;
            let (sig, z) = dsyev(r.as_ref()).map_err(|_| eig_fail.clone())?;
            let tol = sig[0].abs().max(sig[n - 1].abs()) * EPS;
            r.copy_from(&z);
            let keep: Vec<usize> = (0..n).filter(|&j| sig[j] > tol).collect();
            let mut cbar = Mat::<f64>::zeros(keep.len(), n);
            for (k, &j) in keep.iter().enumerate() {
                let f = sig[j].sqrt();
                for i in 0..n {
                    r[(i, j)] *= f;
                    cbar[(k, i)] = r[(i, j)];
                }
            }
            let t = lyap(false, a, cbar, r.as_mut(), 1)?;
            out.scaleo *= t;
        }
    } else {
        out.scaleo = lyap(false, a, c.to_owned(), r.as_mut(), 1)?;
    }

    if rightw && mw > 0 {
        // Ai = [A B*Cw; 0 Aw], Bi = [B*Dw; Bw].
        let nnw = n + nw;
        let mut ai = Mat::<f64>::zeros(nnw, nnw);
        ai.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
        dgemm(Trans::No, Trans::No, 1.0, b, w.c, 0.0, ai.as_mut().submatrix_mut(0, n, n, nw));
        ai.as_mut().submatrix_mut(n, n, nw, nw).copy_from(w.a);
        let mut bi = Mat::<f64>::zeros(nnw, mw);
        dgemm(Trans::No, Trans::No, 1.0, b, w.d, 0.0, bi.as_mut().submatrix_mut(0, 0, n, mw));
        bi.as_mut().submatrix_mut(n, 0, nw, mw).copy_from(w.b);
        let mut si = Mat::<f64>::zeros(nnw, nnw);
        out.scalec = lyap(true, ai.as_ref(), bi, si.as_mut(), 2)?;
        // S*S' = S11*S11' + (1-alphac^2)*S12*S12'.
        for j in 0..n {
            for i in 0..=j {
                s[(i, j)] = si[(i, j)];
            }
        }
        let mut s12 = si.as_ref().submatrix(0, n, n, nw).to_owned();
        if alphac != 0.0 {
            let t = (1.0 - alphac * alphac).sqrt();
            s12 *= faer::Scale(t);
        }
        if alphac < 1.0 && nw > 0 {
            mb04nd(Uplo::Lower, s.as_mut(), s12.as_mut(), Mat::<f64>::zeros(0, n).as_mut(), Mat::<f64>::zeros(0, nw).as_mut())?;
            for j in 0..n {
                if s[(j, j)] < 0.0 {
                    for i in 0..=j {
                        s[(i, j)] = -s[(i, j)];
                    }
                }
            }
        }
        if jobc == Ab09iyGrammian::Enhanced && alphac < 1.0 {
            // X = -A*(S*S') - (S*S')*A' (continuous) or -A*(S*S')*A' + S*S' (discrete).
            let t = s.to_owned();
            let mut ah = a.to_owned();
            mb01wd(dico, Uplo::Upper, Trans::Yes, true, -1.0, 0.0, s.as_mut(), ah.as_mut(), t.as_ref())?;
            let (sig, z) = dsyev(s.as_ref()).map_err(|_| eig_fail.clone())?;
            let tol = sig[0].abs().max(sig[n - 1].abs()) * EPS;
            s.copy_from(&z);
            let keep: Vec<usize> = (0..n).filter(|&j| sig[j] > tol).collect();
            let mut bbar = Mat::<f64>::zeros(n, keep.len());
            for (k, &j) in keep.iter().enumerate() {
                let f = sig[j].sqrt();
                for i in 0..n {
                    s[(i, j)] *= f;
                    bbar[(i, k)] = s[(i, j)];
                }
            }
            let t = lyap(true, a, bbar, s.as_mut(), 2)?;
            out.scalec *= t;
        }
    } else {
        out.scalec = lyap(true, a, b.to_owned(), s.as_mut(), 2)?;
    }
    Ok(out)
}
