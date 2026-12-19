//! AB09IX: B&T / SPA reduced model from Cholesky factors of Grammians (SSS-AB09IX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::ab09dd;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dorgqr::dorgqr;
use crate::la::level2::{dgemv, dtrmv};
use crate::la::level3::{dgemm, dtrmm};
use crate::m::ma02::ma02ad;
use crate::m::mb03::mb03ud;
use crate::types::{Diag, Dico, Part, Side, Trans, Uplo};
use faer::{Col, Mat, MatMut};

/// Model reduction approach (JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionJob {
    /// 'B': square-root Balance & Truncate.
    Bta,
    /// 'F': balancing-free square-root Balance & Truncate.
    BtaFree,
    /// 'S': square-root Singular Perturbation Approximation.
    Spa,
    /// 'P': balancing-free square-root Singular Perturbation Approximation.
    SpaFree,
}

/// Order selection (ORDSEL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrdSel {
    /// 'F': the order NR is fixed on entry.
    Fixed,
    /// 'A': the order is determined from TOL1.
    Auto,
}

/// Result of [`ab09ix`].
#[derive(Debug, Clone)]
pub struct Ab09ixResult {
    /// Order NR of the reduced model.
    pub nr: usize,
    /// NMINR (set to NR for the B&T methods, as in the Fortran).
    pub nminr: usize,
    /// Hankel singular values, decreasing.
    pub hsv: Vec<f64>,
    /// IWARN: 0, 1 (NR > NMINR) or 2 (NR cut at repeated singular values).
    pub iwarn: i32,
}

/// AB09IX: reduce `(A,B,C,D)` with the square-root or balancing-free
/// square-root B&T or SPA method, given the upper triangular Cholesky factors
/// `S` (in `ti`, `P = S S'`) and `R` (in `t`, `Q = R'R`).
/// On exit the leading NR parts of `a`, `b`, `c` hold the reduced model and,
/// for SPA, `d` holds Dr (for B&T, `d` is not referenced). If NR > 0, the
/// leading NMINR-by-N part of `ti` and N-by-NMINR part of `t` hold the
/// truncation matrices. `nr` is the desired order for `OrdSel::Fixed`.
/// `fact_schur` (FACT = 'S') states that `a` is in real Schur form.
///
/// Purpose: Shared truncation step of the AB09 Grammian-based reducers.
/// Rationale: The Fortran sequence (MB03UD SVD, DGEQRF/DORGQR bases, LU
/// solves) is kept so the truncation matrices have the documented form.
/// Reference: Req: SSS-AB09IX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09ix(
    dico: Dico,
    job: ReductionJob,
    fact_schur: bool,
    ordsel: OrdSel,
    nr: usize,
    scalec: f64,
    scaleo: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut ti: MatMut<'_, f64>,
    mut t: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09ixResult> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let spa = matches!(job, ReductionJob::Spa | ReductionJob::SpaFree);
    let bal = matches!(job, ReductionJob::Bta | ReductionJob::Spa);
    let fixord = ordsel == OrdSel::Fixed;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
    }
    if scalec <= 0.0 {
        return Err(Error::IllegalArgument("SCALEC"));
    }
    if scaleo <= 0.0 {
        return Err(Error::IllegalArgument("SCALEO"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if spa && (d.nrows() != p || d.ncols() != m) {
        return Err(Error::IllegalArgument("D"));
    }
    if ti.nrows() != n || ti.ncols() != n {
        return Err(Error::IllegalArgument("TI"));
    }
    if t.nrows() != n || t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if tol2 > 0.0 && !fixord && tol2 > tol1 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09ixResult { nr: 0, nminr: 0, hsv: vec![0.0; n], iwarn: 0 };
    if n.min(m).min(p) == 0 {
        return Ok(res);
    }
    // Save S, then R*S in TI.
    let mut sv = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in 0..=j {
            sv[(i, j)] = ti[(i, j)];
        }
    }
    for j in 0..n {
        dtrmv(
            Uplo::Upper,
            Trans::No,
            Diag::NonUnit,
            t.as_ref().submatrix(0, 0, j + 1, j + 1),
            ti.as_mut().col_mut(j).subrows_mut(0, j + 1),
        );
    }
    // R*S = V*Sigma*UT, UT in TI, V in u.
    let (hsv, v) = mb03ud(true, true, ti.as_mut())
        .map_err(|_| Error::Computation { info: 1, reason: "the computation of Hankel singular values failed" })?;
    let mut u = v.unwrap();
    let hsv: Vec<f64> = hsv.iter().map(|x| x / scalec / scaleo).collect();
    let toldef = n as f64 * EPS;
    let atol = tol2.max(toldef * hsv[0]);
    let mut nminr = n;
    while nminr > 0 && hsv[nminr - 1] <= atol {
        nminr -= 1;
    }
    let mut nr = nr;
    if fixord {
        if nr > nminr {
            nr = nminr;
            res.iwarn = 1;
        }
        if nr > 0 && nr < nminr {
            let skp = hsv[nr - 1];
            if skp - hsv[nr] <= toldef * skp {
                res.iwarn = 2;
                nr -= 1;
                while nr > 0 && hsv[nr - 1] - skp <= toldef * skp {
                    nr -= 1;
                }
            }
        }
    } else {
        let atol = tol1.max(atol);
        nr = hsv[..nminr].iter().take_while(|&&h| h > atol).count();
    }
    res.hsv = hsv;
    res.nminr = nminr;
    if nr == 0 {
        if spa {
            ab09dd(dico, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut())?;
        }
        return Ok(res);
    }
    res.nr = nr;
    let nred = if spa { nminr } else { nr };
    let ns = nred - nr;
    // TI' = R' * [V1 V2] in u.
    dtrmm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, t.as_ref(), u.as_mut().submatrix_mut(0, 0, n, nred));
    // T = S * [U1 U2].
    {
        let utt = ti.as_ref().submatrix(0, 0, nred, n).to_owned();
        ma02ad(Part::Full, utt.as_ref(), t.as_mut().submatrix_mut(0, 0, n, nred))?;
    }
    dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, sv.as_ref(), t.as_mut().submatrix_mut(0, 0, n, nred));
    let orth = |mut x: MatMut<'_, f64>| {
        let tau = dgeqrf(x.as_mut());
        let tau = Col::from_fn(tau.len(), |i| tau[i]);
        dorgqr(x, tau.as_ref());
    };
    if bal {
        for j in 0..nr {
            let s = 1.0 / res.hsv[j].sqrt();
            for i in 0..n {
                t[(i, j)] *= s;
                u[(i, j)] *= s;
            }
        }
    } else {
        orth(t.as_mut().submatrix_mut(0, 0, n, nr));
        orth(u.as_mut().submatrix_mut(0, 0, n, nr));
    }
    if ns > 0 {
        orth(t.as_mut().submatrix_mut(0, nr, n, ns));
        orth(u.as_mut().submatrix_mut(0, nr, n, ns));
    }
    // Transpose TI' into TI.
    ma02ad(Part::Full, u.as_ref().submatrix(0, 0, n, nred), ti.as_mut().submatrix_mut(0, 0, nred, n))?;
    if !bal {
        let blocks = [(0, nr), (nr, ns)];
        for &(k0, k) in blocks.iter().filter(|x| x.1 > 0) {
            let mut w = Mat::<f64>::zeros(k, k);
            dgemm(
                Trans::No,
                Trans::No,
                1.0,
                ti.as_ref().submatrix(k0, 0, k, n),
                t.as_ref().submatrix(0, k0, n, k),
                0.0,
                w.as_mut(),
            );
            let (ipiv, _) = dgetrf(w.as_mut());
            dgetrs(Trans::No, w.as_ref(), &ipiv, ti.as_mut().submatrix_mut(k0, 0, k, n));
        }
    }
    // TI*A*T, exploiting the Schur form of A if given.
    let mut w = Mat::<f64>::zeros(nred, n);
    if fact_schur {
        for j in 0..n {
            let k = (j + 2).min(n);
            dgemv(
                Trans::No,
                1.0,
                ti.as_ref().submatrix(0, 0, nred, k),
                a.as_ref().col(j).subrows(0, k),
                0.0,
                w.as_mut().col_mut(j),
            );
        }
    } else {
        dgemm(Trans::No, Trans::No, 1.0, ti.as_ref().submatrix(0, 0, nred, n), a.as_ref(), 0.0, w.as_mut());
    }
    dgemm(
        Trans::No,
        Trans::No,
        1.0,
        w.as_ref(),
        t.as_ref().submatrix(0, 0, n, nred),
        0.0,
        a.as_mut().submatrix_mut(0, 0, nred, nred),
    );
    let b0 = b.as_ref().to_owned();
    dgemm(Trans::No, Trans::No, 1.0, ti.as_ref().submatrix(0, 0, nred, n), b0.as_ref(), 0.0, b.as_mut().submatrix_mut(0, 0, nred, m));
    let c0 = c.as_ref().to_owned();
    dgemm(Trans::No, Trans::No, 1.0, c0.as_ref(), t.as_ref().submatrix(0, 0, n, nred), 0.0, c.as_mut().submatrix_mut(0, 0, p, nred));
    if spa {
        ab09dd(
            dico,
            nr,
            a.as_mut().submatrix_mut(0, 0, nred, nred),
            b.as_mut().submatrix_mut(0, 0, nred, m),
            c.as_mut().submatrix_mut(0, 0, p, nred),
            d.as_mut(),
        )?;
    } else {
        res.nminr = nr;
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;
    use faer::mat;

    /// Diagonal system with known Grammians: A = diag(-1,-2), B = C' = [1;1].
    fn sys() -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
        let a = mat![[-1.0, 0.0], [0.0, -2.0]];
        let b = mat![[1.0], [1.0]];
        let c = mat![[1.0, 1.0]];
        let d = mat![[0.0]];
        // P = Q = [[1/2, 1/3], [1/3, 1/4]]; upper Cholesky factors.
        let pm = mat![[0.5, 1.0 / 3.0], [1.0 / 3.0, 0.25]];
        let ch = pm.as_ref().llt(faer::Side::Lower).unwrap();
        let l = ch.L().to_owned();
        (a, b, c, d, l)
    }

    #[test]
    fn full_order_preserves_transfer_function() {
        for job in [ReductionJob::Bta, ReductionJob::BtaFree, ReductionJob::Spa, ReductionJob::SpaFree] {
            let (mut a, mut b, mut c, mut d, l) = sys();
            // R = L' gives Q = R'R; S is the upper factor with S S' = P.
            let r = l.transpose().to_owned();
            let pm = &l * l.transpose();
            let s22 = pm[(1, 1)].sqrt();
            let s12 = pm[(0, 1)] / s22;
            let s11 = (pm[(0, 0)] - s12 * s12).sqrt();
            let mut ti = mat![[s11, s12], [0.0, s22]];
            let mut t = r.clone();
            let res = ab09ix(
                Dico::Continuous, job, false, OrdSel::Fixed, 2, 1.0, 1.0,
                a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), ti.as_mut(), t.as_mut(), 0.0, 0.0,
            )
            .unwrap();
            assert_eq!(res.nr, 2);
            assert!(res.hsv[0] >= res.hsv[1]);
            // DC gain C inv(-A) B = 1 + 1/2.
            let inv = a.as_ref().partial_piv_lu().inverse();
            let g = &c * &inv * &b;
            assert!((-g[(0, 0)] + d[(0, 0)] - 1.5).abs() < 1e-10, "{job:?}");
        }
    }

    #[test]
    fn spa_order_one_keeps_dc_gain() {
        let (mut a, mut b, mut c, mut d, l) = sys();
        let pm = &l * l.transpose();
        let s22 = pm[(1, 1)].sqrt();
        let s12 = pm[(0, 1)] / s22;
        let s11 = (pm[(0, 0)] - s12 * s12).sqrt();
        let mut ti = mat![[s11, s12], [0.0, s22]];
        let mut t = l.transpose().to_owned();
        let res = ab09ix(
            Dico::Continuous, ReductionJob::Spa, false, OrdSel::Fixed, 1, 1.0, 1.0,
            a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), ti.as_mut(), t.as_mut(), 0.0, 0.0,
        )
        .unwrap();
        assert_eq!((res.nr, res.nminr, res.iwarn), (1, 2, 0));
        let g = d[(0, 0)] - c[(0, 0)] * b[(0, 0)] / a[(0, 0)];
        assert!((g - 1.5).abs() < 1e-10);
    }
}
