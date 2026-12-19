//! AB09AX: square-root (balancing-free) Balance & Truncate reduction of a stable system with A in real Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::OrdSel;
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
use crate::s::sb03::sb03ou;
use crate::types::{Diag, Dico, Part, Side, Trans, Uplo};
use faer::{Col, Mat, MatMut};

/// Balancing option (JOB) of AB09AX / AB09BX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09axJob {
    /// 'B': square-root (balanced) method.
    Balanced,
    /// 'N': balancing-free square-root method.
    BalancingFree,
}

/// Result of [`ab09ax`].
#[derive(Debug, Clone)]
pub struct Ab09axResult {
    /// Order NR of the reduced model.
    pub nr: usize,
    /// Hankel singular values, decreasing (zeros when the routine returns early, as HSV is then unset in the Fortran).
    pub hsv: Vec<f64>,
    /// IWARN = 1: the fixed order NR was reduced to 0 because HSV(NR) is negligible.
    pub iwarn: i32,
}

/// Purpose: Shared Hammarling step: upper Cholesky factors S (in `ti`, P = S S') and R (in `t`, Q = R'R).
/// Rationale: SB03OU on B and C as in the Fortran; only the first call's failure is reported (INFO = 1).
/// Assumptions: `a` is stable and in real Schur form.
/// Constraints: the second SB03OU result is not checked, as in the Fortran.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09ax_factors(
    discr: bool,
    a: faer::MatRef<'_, f64>,
    b: faer::MatRef<'_, f64>,
    c: faer::MatRef<'_, f64>,
    mut ti: MatMut<'_, f64>,
    mut t: MatMut<'_, f64>,
) -> Result<(f64, f64)> {
    let bad = Error::Computation { info: 1, reason: "the state matrix A is unstable or not in real Schur form" };
    let mut w = b.to_owned();
    let r = sb03ou(discr, true, a, w.as_mut(), ti.as_mut()).map_err(|_| bad.clone())?;
    if r.perturbed {
        return Err(bad);
    }
    let scalec = r.scale;
    let mut w = c.to_owned();
    let scaleo = sb03ou(discr, false, a, w.as_mut(), t.as_mut()).map(|r| r.scale).unwrap_or(1.0);
    Ok((scalec, scaleo))
}

/// Purpose: Hankel singular values and SVD factors of R*S: returns (S saved, V (N-by-N), HSV scaled).
/// Rationale: DTRMV column loop then MB03UD, as in the Fortran; on exit `ti` holds U' (MB03UD right vectors).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09ax_hsv(
    mut ti: MatMut<'_, f64>,
    t: faer::MatRef<'_, f64>,
    scalec: f64,
    scaleo: f64,
) -> Result<(Mat<f64>, Mat<f64>, Vec<f64>)> {
    let n = ti.nrows();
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
            t.submatrix(0, 0, j + 1, j + 1),
            ti.as_mut().col_mut(j).subrows_mut(0, j + 1),
        );
    }
    let (hsv, v) = mb03ud(true, true, ti.as_mut())
        .map_err(|_| Error::Computation { info: 2, reason: "the computation of Hankel singular values failed" })?;
    let hsv = hsv.iter().map(|x| x / scalec / scaleo).collect();
    Ok((sv, v.unwrap(), hsv))
}

/// Purpose: QR-orthonormalise the columns of `x` (DGEQRF + DORGQR).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09ax_orth(mut x: MatMut<'_, f64>) {
    let tau = dgeqrf(x.as_mut());
    let tau = Col::from_fn(tau.len(), |i| tau[i]);
    dorgqr(x, tau.as_ref());
}

/// Purpose: Ar = TI*A*T, Br = TI*B, Cr = C*T for the leading `k` states, using the Schur form of A.
/// Rationale: DGEMV over the nonzero leading min(j+2, n) rows of column j, then DGEMM, as in the Fortran.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09ax_project(
    k: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    ti: faer::MatRef<'_, f64>,
    t: faer::MatRef<'_, f64>,
) {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let mut w = Mat::<f64>::zeros(k, n);
    for j in 0..n {
        let kk = (j + 2).min(n);
        dgemv(Trans::No, 1.0, ti.submatrix(0, 0, k, kk), a.as_ref().col(j).subrows(0, kk), 0.0, w.as_mut().col_mut(j));
    }
    dgemm(Trans::No, Trans::No, 1.0, w.as_ref(), t.submatrix(0, 0, n, k), 0.0, a.as_mut().submatrix_mut(0, 0, k, k));
    let b0 = b.as_ref().to_owned();
    dgemm(Trans::No, Trans::No, 1.0, ti.submatrix(0, 0, k, n), b0.as_ref(), 0.0, b.as_mut().submatrix_mut(0, 0, k, m));
    let c0 = c.as_ref().to_owned();
    dgemm(Trans::No, Trans::No, 1.0, c0.as_ref(), t.submatrix(0, 0, n, k), 0.0, c.as_mut().submatrix_mut(0, 0, p, k));
}

/// Purpose: TI(k0:k0+k, :) := inv(TI_blk * T_blk) * TI_blk for the balancing-free method.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub(crate) fn ab09ax_bfsolve(k0: usize, k: usize, ti: MatMut<'_, f64>, t: faer::MatRef<'_, f64>) {
    let n = ti.ncols();
    let mut w = Mat::<f64>::zeros(k, k);
    dgemm(Trans::No, Trans::No, 1.0, ti.as_ref().submatrix(k0, 0, k, n), t.submatrix(0, k0, n, k), 0.0, w.as_mut());
    let (ipiv, _) = dgetrf(w.as_mut());
    dgetrs(Trans::No, w.as_ref(), &ipiv, ti.submatrix_mut(k0, 0, k, n));
}

/// AB09AX: reduced order model `(Ar,Br,Cr)` of the stable system `(A,B,C)`,
/// `a` in real Schur form, by the square-root (`Balanced`) or balancing-free
/// square-root (`BalancingFree`) Balance & Truncate method. On exit the
/// leading NR parts of `a`, `b`, `c` hold the reduced model and, if NR > 0,
/// the leading NR-by-N part of `ti` and N-by-NR part of `t` hold the
/// truncation matrices (`ti`, `t` are N-by-N). `nr` is the desired order for
/// `OrdSel::Fixed`; `tol` the HSV threshold for `OrdSel::Auto`.
///
/// Errors: `Computation` 1 (A unstable / not Schur, from SB03OU), 2 (SVD failed).
///
/// Purpose: Balance & Truncate kernel used by AB09AD.
/// Rationale: Same LAPACK sequence as the Fortran (SB03OU, MB03UD, DGEQRF/DORGQR, DGETRF/DGETRS).
/// Assumptions: `a` is in real Schur form (only its upper Hessenberg part is used in the projection).
/// Constraints: no workspace arguments; the packed/unpacked S storage choice of the Fortran is not needed.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09ax(
    dico: Dico,
    job: Ab09axJob,
    ordsel: OrdSel,
    nr: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut ti: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ab09axResult> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let discr = dico == Dico::Discrete;
    let bal = job == Ab09axJob::Balanced;
    let mut fixord = ordsel == OrdSel::Fixed;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if t.nrows() != n || t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if ti.nrows() != n || ti.ncols() != n {
        return Err(Error::IllegalArgument("TI"));
    }
    let mut res = Ab09axResult { nr: 0, hsv: vec![0.0; n], iwarn: 0 };
    if n.min(m).min(p) == 0 || (fixord && nr == 0) {
        return Ok(res);
    }
    let rtol = n as f64 * EPS;
    let (scalec, scaleo) = ab09ax_factors(discr, a.as_ref(), b.as_ref(), c.as_ref(), ti.as_mut(), t.as_mut())?;
    let (sv, mut u, hsv) = ab09ax_hsv(ti.as_mut(), t.as_ref(), scalec, scaleo)?;
    let mut atol = rtol * hsv[0];
    let mut nr = nr;
    if fixord {
        if nr > 0 && hsv[nr - 1] <= atol {
            nr = 0;
            res.iwarn = 1;
            fixord = false;
        }
    } else {
        atol = tol.max(atol);
        nr = 0;
    }
    if !fixord {
        nr = hsv.iter().take_while(|&&h| h > atol).count();
    }
    res.hsv = hsv;
    res.nr = nr;
    if nr == 0 {
        return Ok(res);
    }
    // TI' = R' * V1 in u; T = S * U1.
    dtrmm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, t.as_ref(), u.as_mut().submatrix_mut(0, 0, n, nr));
    {
        let ut = ti.as_ref().submatrix(0, 0, nr, n).to_owned();
        ma02ad(Part::Full, ut.as_ref(), t.as_mut().submatrix_mut(0, 0, n, nr))?;
    }
    dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, sv.as_ref(), t.as_mut().submatrix_mut(0, 0, n, nr));
    if bal {
        for j in 0..nr {
            let s = 1.0 / res.hsv[j].sqrt();
            for i in 0..n {
                t[(i, j)] *= s;
                u[(i, j)] *= s;
            }
        }
    } else {
        ab09ax_orth(t.as_mut().submatrix_mut(0, 0, n, nr));
        ab09ax_orth(u.as_mut().submatrix_mut(0, 0, n, nr));
    }
    ma02ad(Part::Full, u.as_ref().submatrix(0, 0, n, nr), ti.as_mut().submatrix_mut(0, 0, nr, n))?;
    if !bal {
        ab09ax_bfsolve(0, nr, ti.as_mut(), t.as_ref());
    }
    ab09ax_project(nr, a.as_mut(), b.as_mut(), c.as_mut(), ti.as_ref(), t.as_ref());
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;
    use faer::mat;

    #[test]
    fn full_order_preserves_dc_gain() {
        for job in [Ab09axJob::Balanced, Ab09axJob::BalancingFree] {
            let mut a = mat![[-1.0, 0.3], [0.0, -2.0]];
            let mut b = mat![[1.0], [1.0]];
            let mut c = mat![[1.0, 1.0]];
            let g0 = &c * a.as_ref().partial_piv_lu().inverse() * &b;
            let (mut t, mut ti) = (Mat::zeros(2, 2), Mat::zeros(2, 2));
            let r = ab09ax(Dico::Continuous, job, OrdSel::Fixed, 2, a.as_mut(), b.as_mut(), c.as_mut(), t.as_mut(), ti.as_mut(), 0.0)
                .unwrap();
            assert_eq!((r.nr, r.iwarn), (2, 0));
            assert!(r.hsv[0] >= r.hsv[1] && r.hsv[1] > 0.0);
            let g = &c * a.as_ref().partial_piv_lu().inverse() * &b;
            assert!((g[(0, 0)] - g0[(0, 0)]).abs() < 1e-12, "{job:?}");
        }
    }

    #[test]
    fn rejects_bad_nr() {
        let (mut a, mut b, mut c) = (Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 1), Mat::<f64>::zeros(1, 2));
        let (mut t, mut ti) = (Mat::zeros(2, 2), Mat::zeros(2, 2));
        let r = ab09ax(Dico::Continuous, Ab09axJob::Balanced, OrdSel::Fixed, 3, a.as_mut(), b.as_mut(), c.as_mut(), t.as_mut(), ti.as_mut(), 0.0);
        assert!(matches!(r, Err(Error::IllegalArgument("NR"))));
    }
}
