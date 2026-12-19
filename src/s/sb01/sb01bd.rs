//! SB01BD: pole assignment for a multi-input system by the Schur method
//! (Varga's robust algorithm) (SSS-SB01BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb01bx::sb01bx;
use super::sb01by::sb01by_rot;
use crate::a::ab09::Stdom;
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dlaexc::dlaexc;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::level3::dgemm;
use crate::m::mb03::{mb03qd, mb03qy, JobU};
use crate::types::{Dico, Trans};
use faer::{ColMut, Mat, MatMut, MatRef};

/// Result of [`sb01bd`].
#[derive(Debug, Clone)]
pub struct Sb01bd {
    /// `m x n` state feedback F.
    pub f: Mat<f64>,
    /// Orthogonal Z reducing `A + B*F` to real Schur form.
    pub z: Mat<f64>,
    /// Number of fixed ("good") eigenvalues of A.
    pub nfp: usize,
    /// Number of assigned eigenvalues.
    pub nap: usize,
    /// Number of uncontrollable eigenvalues detected.
    pub nup: usize,
    /// Number of violations of `norm(F) <= 100*norm(A)/norm(B)` (IWARN).
    pub iwarn: usize,
    /// Fortran INFO = 3 (too few eigenvalues given) or 4 (a complex pair
    /// cannot be placed on a real eigenvalue); 0 otherwise. The outputs are
    /// valid in all three cases.
    pub info: i32,
}

/// SB01BD: find F such that `A + B*F` has the `np = wr.len()` eigenvalues
/// `wr + i*wi` in place of the eigenvalues of A with real part (`Continuous`)
/// or modulus (`Discrete`) not less than `alpha`. On exit `a` holds
/// `Z'*(A+B*F)*Z` (zero below the subdiagonal) and the leading NAP entries of
/// `wr`, `wi` the assigned eigenvalues. `tol <= 0` selects
/// `n*EPS*max(norm1(A), norm1(B))`.
/// Errors: INFO = 1 (Schur reduction failed), 2 (reordering failed).
///
/// Purpose: Port of SLICOT SB01BD.
/// Rationale: Same block choices, swaps and updates as the Fortran.
/// Assumptions: when SB01BY finds a 2x2 block uncontrollable, the Fortran
/// reads the rotation sine from DWORK(KFI+IB), which is FI(1,2) only for
/// M = 2 (for other M it is a stale workspace entry); this port uses
/// FI(1,2) = -SU, the value the Fortran comments describe.
/// Reference: Req: SSS-SB01BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb01bd(
    dico: Dico,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    b: MatRef<'_, f64>,
    wr: &mut [f64],
    wi: &mut [f64],
    tol: f64,
) -> Result<Sb01bd> {
    let n = a.nrows();
    let m = b.ncols();
    let np = wr.len();
    let discr = dico == Dico::Discrete;
    if discr && alpha < 0.0 {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if wi.len() != np {
        return Err(Error::IllegalArgument("WI"));
    }
    let mut f = Mat::<f64>::zeros(m, n);
    let mut z = Mat::<f64>::zeros(n, n);
    let mut out = Sb01bd { f: Mat::zeros(m, n), z: Mat::zeros(n, n), nfp: 0, nap: 0, nup: 0, iwarn: 0, info: 0 };
    if n == 0 {
        return Ok(out);
    }
    let anorm = dlange(Norm::One, a.as_ref());
    let bnorm = dlange(Norm::One, b);
    let (toler, tolerb) = if tol <= 0.0 {
        let x = dlamch(Mach::Eps);
        (n as f64 * anorm.max(bnorm) * x, n as f64 * bnorm * x)
    } else {
        (tol, tol)
    };
    let mut ewr = vec![0.0; n];
    let mut ewi = vec![0.0; n];
    dgees(a.as_mut(), z.as_mut(), &mut ewr, &mut ewi)
        .map_err(|_| Error::Computation { info: 1, reason: "the reduction of A to a real Schur form failed" })?;
    let nfp = mb03qd(dico, Stdom::Stable, JobU::Update, 0, n - 1, alpha, a.as_mut(), z.as_mut())?;
    out.nfp = nfp;
    if bnorm <= tolerb {
        out.nup = n;
        out.z = z;
        out.f = f;
        return Ok(out);
    }
    let rmax = 100.0 * anorm / bnorm;
    let fail2 = || Error::Computation { info: 2, reason: "the reordering of the real Schur form failed" };
    // Last ib rows of Z'*B (Z columns nl..nl+ib, 1-based nl).
    let zb = |z: &Mat<f64>, nl: usize, ib: usize| -> Mat<f64> {
        let mut g = Mat::<f64>::zeros(ib, m);
        dgemm(Trans::Yes, Trans::No, 1.0, z.as_ref().subcols(nl - 1, ib), b, 0.0, g.as_mut());
        g
    };
    let (mut nap, mut nup, mut iwarn, mut info) = (0usize, 0usize, 0usize, 0i32);
    let mut npr = 0usize;
    let mut npc = 0usize;
    let mut ipc = 1usize;
    if nfp < n {
        let mut nlow = nfp + 1;
        let mut nsup = n;
        // Real eigenvalues first, complex ones last.
        for i in 1..=np {
            if wi[i - 1] == 0.0 {
                npr += 1;
                let k = i - npr;
                if k > 0 {
                    let s = wr[i - 1];
                    for j in (npr..=npr + k - 1).rev() {
                        wr[j] = wr[j - 1];
                        wi[j] = wi[j - 1];
                    }
                    wr[npr - 1] = s;
                    wi[npr - 1] = 0.0;
                }
            }
        }
        npc = np - npr;
        ipc = npr + 1;
        while nlow <= nsup && info == 0 {
            let mut ib = 1;
            if nlow < nsup && a[(nsup - 1, nsup - 2)] != 0.0 {
                ib = 2;
            }
            let mut nl = nsup + 1 - ib;
            let mut g = zb(&z, nl, ib);
            if dlange(Norm::One, g.as_ref()) <= tolerb {
                nsup -= ib;
                nup += ib;
                continue;
            }
            if nap == np {
                info = 3;
                continue;
            }
            if ib == 1 && npr == 0 && nlow == nsup {
                info = 4;
                continue;
            }
            let mut simplb = true;
            if (ib == 1 && npr == 0) || (ib == 1 && npr == 1 && nsup > nlow && npr + npc > nsup - nlow + 1) {
                if nsup > 2 {
                    if a[(nsup - 2, nsup - 3)] != 0.0 {
                        if !dlaexc(a.as_mut(), Some(z.as_mut()), nsup - 3, 2, 1) {
                            return Err(fail2());
                        }
                    } else {
                        simplb = false;
                    }
                } else {
                    simplb = false;
                }
                ib = 2;
            }
            nl = nsup + 1 - ib;
            g = zb(&z, nl, ib);
            if dlange(Norm::One, g.as_ref()) <= tolerb {
                nsup -= ib;
                nup += ib;
                continue;
            }
            if nap + ib > np {
                info = 3;
                continue;
            }
            let (s, p);
            if ib == 1 {
                let x = a[(nsup - 1, nsup - 1)];
                s = sb01bx(x, x, ColMut::from_slice_mut(&mut wr[..npr]), None)?.0;
                p = s;
                npr -= 1;
            } else if simplb {
                let (x, y) = mb03qy(nl - 1, a.as_mut(), z.as_mut())?;
                if npc > 1 {
                    let r = ipc - 1..ipc - 1 + npc;
                    (s, p) = sb01bx(
                        x,
                        y,
                        ColMut::from_slice_mut(&mut wr[r.clone()]),
                        Some(ColMut::from_slice_mut(&mut wi[r])),
                    )?;
                    npc -= 2;
                } else {
                    let s1 = sb01bx(x, x, ColMut::from_slice_mut(&mut wr[..npr]), None)?.0;
                    let y1 = sb01bx(x, x, ColMut::from_slice_mut(&mut wr[..npr - 1]), None)?.0;
                    p = s1 * y1;
                    s = s1 + y1;
                    npr -= 2;
                }
            } else {
                let x = (a[(nl - 1, nl - 1)] + a[(nsup - 1, nsup - 1)]) / 2.0;
                let r = ipc - 1..ipc - 1 + npc;
                (s, p) = sb01bx(
                    x,
                    0.0,
                    ColMut::from_slice_mut(&mut wr[r.clone()]),
                    Some(ColMut::from_slice_mut(&mut wi[r])),
                )?;
                npc -= 2;
            }
            let mut a2 = Mat::<f64>::zeros(ib, ib);
            a2[(0, 0)] = a[(nl - 1, nl - 1)];
            if ib > 1 {
                a2[(0, 1)] = a[(nl - 1, nsup - 1)];
                a2[(1, 0)] = a[(nsup - 1, nl - 1)];
                a2[(1, 1)] = a[(nsup - 1, nsup - 1)];
            }
            match sb01by_rot(s, p, a2.as_mut(), g.as_mut(), toler)? {
                Err(cs) => {
                    if ib == 1 {
                        nsup -= 1;
                        npr += 1;
                        nup += 1;
                    } else {
                        let (c, sn) = (cs[0], cs[1]);
                        drot_rows(a.as_mut(), nl - 1, nsup - 1, nl - 1..n, c, sn);
                        drot_cols(a.as_mut(), nl - 1, nsup - 1, 0..n, c, sn);
                        drot_cols(z.as_mut(), nl - 1, nsup - 1, 0..n, c, sn);
                        a[(nsup - 1, nl - 1)] = 0.0;
                        nsup = nl;
                        nup += 1;
                        npc += 2;
                    }
                }
                Ok(fi) => {
                    dgemm(Trans::No, Trans::Yes, 1.0, fi.as_ref(), z.as_ref().subcols(nl - 1, ib), 1.0, f.as_mut());
                    if dlange(Norm::One, fi.as_ref()) > rmax {
                        iwarn += 1;
                    }
                    let mut w = Mat::<f64>::zeros(n, ib);
                    dgemm(Trans::No, Trans::No, 1.0, b, fi.as_ref(), 0.0, w.as_mut());
                    dgemm(
                        Trans::Yes,
                        Trans::No,
                        1.0,
                        z.as_ref().subcols(0, nsup),
                        w.as_ref(),
                        1.0,
                        a.as_mut().submatrix_mut(0, nl - 1, nsup, ib),
                    );
                    if ib == 2 {
                        mb03qy(nl - 1, a.as_mut(), z.as_mut())?;
                    }
                    nap += ib;
                    if nlow + ib <= nsup {
                        let mut ncur1 = nsup - ib;
                        let mut nmoves = 1;
                        if ib == 2 && a[(nsup - 1, nsup - 2)] == 0.0 {
                            ib = 1;
                            nmoves = 2;
                        }
                        while nmoves > 0 {
                            let mut ncur = ncur1;
                            while ncur >= nlow {
                                let mut ib1 = 1;
                                if ncur > nlow && a[(ncur - 1, ncur - 2)] != 0.0 {
                                    ib1 = 2;
                                }
                                if !dlaexc(a.as_mut(), Some(z.as_mut()), ncur - ib1, ib1, ib) {
                                    return Err(fail2());
                                }
                                ncur -= ib1;
                            }
                            nmoves -= 1;
                            ncur1 += 1;
                            nlow += ib;
                        }
                    } else {
                        nlow += ib;
                    }
                }
            }
        }
    }
    for j in 0..n {
        for i in j + 2..n {
            a[(i, j)] = 0.0;
        }
    }
    if nap > 0 {
        let k = ipc - npr - 1;
        for i in 0..k {
            wr.swap(npr + i, i);
        }
        if nap > k {
            let j = nap - k;
            let src = ipc - 1 + npc;
            for i in 0..j {
                wr.swap(src + i, k + i);
                wi.swap(src + i, k + i);
            }
        }
    }
    out.f = f;
    out.z = z;
    out.nap = nap;
    out.nup = nup;
    out.iwarn = iwarn;
    out.info = info;
    Ok(out)
}
