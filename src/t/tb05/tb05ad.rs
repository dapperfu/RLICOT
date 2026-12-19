//! TB05AD: frequency response matrix of a state-space system (SSS-TB05AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgebal::{dgebal, BalanceJob};
use crate::la::dgees::lahqr;
use crate::la::dgehrd::dgehrd;
use crate::la::dormhr::dormhr;
use crate::m::mb02::{mb02rz, mb02sz, mb02tz, CondNorm, TransC};
use crate::types::{Side, Trans};
use faer::{c64, Mat, MatMut};

/// What TB05AD computes besides G (Fortran BALEIG).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalEig {
    /// 'N': no balancing, eigenvalues or condition estimate.
    None,
    /// 'C': condition estimate only (no balancing).
    Condition,
    /// 'B' or 'E': balance A and compute its eigenvalues (with `InitA::General`).
    Eigenvalues,
    /// 'A': balance, eigenvalues and condition estimate.
    All,
}

/// Form of A on entry (Fortran INITA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitA {
    /// 'G': general A; it is reduced to Hessenberg form.
    General,
    /// 'H': A already upper Hessenberg (as left by an earlier `General` call).
    Hessenberg,
}

/// Result of [`tb05ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb05ad {
    /// `p x m` frequency response `G(freq) = C (freq I - A)^-1 B`.
    pub g: Mat<c64>,
    /// `n x m` product `H^-1 B` with `H = freq I - A` (transformed A, B).
    pub hinvb: Mat<c64>,
    /// Reciprocal condition estimate of H in the 1-norm (`BalEig::Condition`
    /// or `All`); 1 otherwise.
    pub rcond: f64,
    /// Real and imaginary parts of the eigenvalues of A (computed with
    /// `InitA::General` and `Eigenvalues` or `All`; empty otherwise).
    pub evre: Vec<f64>,
    pub evim: Vec<f64>,
    /// Warning (Fortran INFO = 1): the QR iteration did not find all
    /// eigenvalues; the frequency response was still computed.
    pub eig_failed: bool,
}

/// TB05AD: evaluate `G(freq) = C (freq I - A)^-1 B` for real `a` (`n x n`),
/// `b` (`n x m`), `c` (`p x n`). With `InitA::General`, A is (optionally
/// balanced and) reduced to upper Hessenberg form in place, with the
/// reflectors below its subdiagonal as DGEHRD leaves them, and B and C are
/// transformed accordingly, so later calls can use `InitA::Hessenberg`.
///
/// Errors: `Computation { info: 2 }` when `freq` is too near an eigenvalue
/// of A (H exactly singular, or `rcond < EPS` when it is estimated).
/// Reference: Req: SSS-TB05AD, plans/20261218_173616_complete-slicot-port.md
pub fn tb05ad(
    baleig: BalEig,
    inita: InitA,
    freq: c64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Tb05ad> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let cond = matches!(baleig, BalEig::Condition | BalEig::All);
    let balance = matches!(baleig, BalEig::Eigenvalues | BalEig::All);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let zero = c64::new(0.0, 0.0);
    let mut out = Tb05ad {
        g: Mat::from_fn(p, m, |_, _| zero),
        hinvb: Mat::from_fn(n, m, |_, _| zero),
        rcond: 1.0,
        evre: Vec::new(),
        evim: Vec::new(),
        eig_failed: false,
    };
    if n == 0 {
        return Ok(out);
    }
    if inita == InitA::General {
        let job = if balance { BalanceJob::Both } else { BalanceJob::None };
        let bal = dgebal(job, a.as_mut())?;
        let (low, igh) = (bal.ilo + 1, bal.ihi);
        if balance {
            let sc = &bal.scale;
            for j in 1..=n {
                let mut jj = j;
                if jj < low || jj > igh {
                    if jj < low {
                        jj = low - jj;
                    }
                    let jp = sc[jj - 1] as usize;
                    if jp != jj {
                        for k in 0..m {
                            let t = b[(jj - 1, k)];
                            b[(jj - 1, k)] = b[(jp - 1, k)];
                            b[(jp - 1, k)] = t;
                        }
                        for k in 0..p {
                            let t = c[(k, jj - 1)];
                            c[(k, jj - 1)] = c[(k, jp - 1)];
                            c[(k, jp - 1)] = t;
                        }
                    }
                }
            }
            if igh != low {
                for j in low - 1..igh {
                    let t = sc[j];
                    for k in 0..m {
                        b[(j, k)] *= 1.0 / t;
                    }
                    for k in 0..p {
                        c[(k, j)] *= t;
                    }
                }
            }
        }
        let tau = dgehrd(bal.ilo, bal.ihi, a.as_mut());
        let tau: Vec<f64> = tau.iter().copied().collect();
        dormhr(Side::Left, Trans::Yes, a.as_ref(), &tau, b.as_mut());
        dormhr(Side::Right, Trans::No, a.as_ref(), &tau, c.as_mut());
        if balance {
            // DHSEQR('E', 'N'): eigenvalues of the Hessenberg matrix; A itself is kept.
            let mut h = Mat::from_fn(n, n, |i, j| if i <= j + 1 { a[(i, j)] } else { 0.0 });
            let mut z = Mat::<f64>::identity(n, n);
            out.evre = vec![0.0; n];
            out.evim = vec![0.0; n];
            for i in (0..bal.ilo).chain(bal.ihi..n) {
                out.evre[i] = h[(i, i)];
            }
            if bal.ilo < bal.ihi {
                let info = lahqr(h.as_mut(), low, igh, &mut out.evre, &mut out.evim, z.as_mut());
                out.eig_failed = info > 0;
            }
        }
    }
    // H := freq I - A (Hessenberg part).
    let mut h = Mat::from_fn(n, n, |i, j| if i <= j + 1 { c64::new(-a[(i, j)], 0.0) } else { zero });
    for j in 0..n {
        h[(j, j)] += freq;
    }
    let mut hnorm = 0.0f64;
    if cond {
        for j in 0..n {
            let mut t = h[(j, j)].norm() + (0..j).map(|i| a[(i, j)].abs()).sum::<f64>();
            if j + 1 < n {
                t += a[(j + 1, j)].abs();
            }
            hnorm = hnorm.max(t);
        }
    }
    let singular = || Error::Computation { info: 2, reason: "FREQ is too near an eigenvalue of A" };
    let ipiv = mb02sz(h.as_mut()).map_err(|e| match e {
        Error::Computation { .. } => singular(),
        e => e,
    })?;
    if cond {
        out.rcond = mb02tz(CondNorm::One, hnorm, h.as_ref(), &ipiv)?;
        if out.rcond < EPS {
            return Err(singular());
        }
    }
    let mut x = Mat::from_fn(n, m, |i, j| c64::new(b[(i, j)], 0.0));
    mb02rz(TransC::No, h.as_ref(), &ipiv, x.as_mut())?;
    for j in 0..m {
        for i in 0..p {
            let mut s = zero;
            for k in 0..n {
                s += x[(k, j)] * c[(i, k)];
            }
            out.g[(i, j)] = s;
        }
    }
    out.hinvb = x;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn matches_direct_formula_and_reuses_hessenberg() {
        // A = diag(-1, -2), B = [1; 1], C = [1 1]: G(s) = 1/(s+1) + 1/(s+2).
        let a0 = mat![[-1.0, 0.5], [0.0, -2.0]];
        let s = c64::new(0.0, 1.0);
        let (mut a, mut b, mut c) = (a0.clone(), mat![[1.0], [1.0]], mat![[1.0, 1.0]]);
        let r = tb05ad(BalEig::All, InitA::General, s, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        // (sI - A)^-1 = [[1/(s+1), 0.5/((s+1)(s+2))], [0, 1/(s+2)]].
        let one = c64::new(1.0, 0.0);
        let e = one / (s + 1.0) + c64::new(0.5, 0.0) / ((s + 1.0) * (s + 2.0)) + one / (s + 2.0);
        assert!((r.g[(0, 0)] - e).norm() < 1e-12);
        let mut ev = r.evre.clone();
        ev.sort_by(f64::total_cmp);
        assert_eq!(ev, vec![-2.0, -1.0]);
        assert!(r.rcond > 0.0 && r.rcond <= 1.0);
        let r2 = tb05ad(BalEig::None, InitA::Hessenberg, s, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        assert!((r2.g[(0, 0)] - e).norm() < 1e-12);
    }

    #[test]
    fn singular_frequency() {
        let (mut a, mut b, mut c) = (mat![[2.0]], mat![[1.0]], mat![[1.0]]);
        let r = tb05ad(BalEig::None, InitA::General, c64::new(2.0, 0.0), a.as_mut(), b.as_mut(), c.as_mut());
        assert!(matches!(r, Err(Error::Computation { info: 2, .. })));
    }
}
