//! FB01TD: square root information filter step, controller Hessenberg form (SSS-FB01TD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlange::Norm;
use crate::la::level1::{daxpy, ddot};
use crate::la::level2::dtrmv;
use crate::la::level3::dtrmm;
use crate::m::mb02::mb02od;
use crate::m::mb04::{mb04id, mb04kd};
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Col, ColMut, ColRef, Mat, MatMut, MatRef};

/// FB01TD: one recursion of the square root information filter with
/// `(ainv, ainvb)` = `(A^-1, A^-1 B)` in upper controller Hessenberg form
/// (entries of `ainv` more than M rows below the diagonal and of `ainvb`
/// below the diagonal are not referenced).
///
/// `sinv` (N-by-N, upper triangle) is updated to `S^-1(i+1)`, `qinv`
/// (M-by-M, upper triangle) to `(QINOV)^-1/2`, `e` (length P) receives the
/// estimated error. `rinv = Some(R^-1/2)` (P-by-P, upper triangle) with `c`
/// the output matrix, or `None` when `c` already holds `R^-1/2 C`
/// (Fortran MULTRC = 'P'). With `compute_x` (JOBX = 'X') `x` receives
/// `X(i+1)` and the reciprocal 1-norm condition estimate of `S^-1(i+1)` is
/// returned; otherwise `x` receives `S^-1(i+1) X(i+1)` and `None` is
/// returned. `tol <= 0` uses `N*N*EPS`. INFO = 1 (Computation) when
/// `S^-1(i+1)` is numerically singular; `sinv`, `qinv`, `e` are then set and
/// `x` holds `S^-1(i+1) X(i+1)`.
///
/// Purpose: Kalman filtering in square root information form.
/// Rationale: The pre-array blocks are built in separate matrices instead of the Fortran workspace; the reflectors are the same MB04KD/MB04ID ones.
/// Reference: Req: SSS-FB01TD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn fb01td(
    compute_x: bool,
    mut sinv: MatMut<'_, f64>,
    ainv: MatRef<'_, f64>,
    ainvb: MatRef<'_, f64>,
    rinv: Option<MatRef<'_, f64>>,
    c: MatRef<'_, f64>,
    mut qinv: MatMut<'_, f64>,
    mut x: ColMut<'_, f64>,
    rinvy: ColRef<'_, f64>,
    z: ColRef<'_, f64>,
    mut e: ColMut<'_, f64>,
    tol: f64,
) -> Result<Option<f64>> {
    let n = sinv.nrows();
    let m = qinv.nrows();
    let p = c.nrows();
    if sinv.ncols() != n {
        return Err(Error::IllegalArgument("SINV"));
    }
    if ainv.nrows() != n || ainv.ncols() != n {
        return Err(Error::IllegalArgument("AINV"));
    }
    if ainvb.nrows() != n || ainvb.ncols() != m {
        return Err(Error::IllegalArgument("AINVB"));
    }
    if let Some(r) = rinv {
        if r.nrows() != p || r.ncols() != p {
            return Err(Error::IllegalArgument("RINV"));
        }
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if qinv.ncols() != m {
        return Err(Error::IllegalArgument("QINV"));
    }
    if x.nrows() != n || rinvy.nrows() != p || z.nrows() != m || e.nrows() != p {
        return Err(Error::IllegalArgument("X"));
    }
    if n.max(p) == 0 {
        return Ok(compute_x.then_some(1.0));
    }
    // SINV x [AINVB AINV], with the zero pattern of the Hessenberg form.
    let mut w = Mat::<f64>::from_fn(n, m + n, |i, j| {
        if j < m {
            if i <= j { ainvb[(i, j)] } else { 0.0 }
        } else if i <= j {
            ainv[(i, j - m)]
        } else {
            0.0
        }
    });
    for j in 0..m + n {
        dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, sinv.as_ref(), w.as_mut().col_mut(j));
    }
    let mut zq = z.to_owned();
    dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, qinv.as_ref(), zq.as_mut());
    dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, sinv.as_ref(), x.as_mut());
    // Step 1: annihilate SINV x AINVB.
    let (mut wa, mut wb) = w.as_mut().split_at_col_mut(m);
    let mut d = Mat::<f64>::zeros(m, n);
    let tau = mb04kd(Part::Upper, qinv.as_mut(), wa.as_mut(), wb.as_mut(), d.as_mut())?;
    if n == 0 {
        e.copy_from(rinvy);
        return Ok(compute_x.then_some(1.0));
    }
    for i in 0..m {
        let len = (i + 1).min(n);
        let v = wa.as_ref().col(i).subrows(0, len);
        let s = zq[i] + ddot(v, x.as_ref().subrows(0, len));
        daxpy(-tau[i] * s, v, x.as_mut().subrows_mut(0, len));
    }
    // Step 2: QR of [RINV x C, RINV x Y; SINV x AINV, SINV x X].
    let mut w2 = Mat::<f64>::from_fn(p + n, n, |i, j| {
        if i < p {
            c[(i, j)]
        } else if i - p <= j + m {
            wb[(i - p, j)]
        } else {
            0.0
        }
    });
    if let Some(r) = rinv {
        dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, r, w2.as_mut().subrows_mut(0, p));
    }
    let mut rhs = Mat::<f64>::from_fn(p + n, 1, |i, _| if i < p { rinvy[i] } else { x[i - p] });
    mb04id(n.saturating_sub(m + 1), w2.as_mut(), rhs.as_mut())?;
    for j in 0..n {
        for i in 0..=j {
            sinv[(i, j)] = w2[(i, j)];
        }
        x[j] = rhs[(j, 0)];
    }
    for i in 0..p {
        e[i] = rhs[(n + i, 0)];
    }
    if !compute_x {
        return Ok(None);
    }
    let mut xs = Mat::<f64>::from_fn(n, 1, |i, _| x[i]);
    let rcond = mb02od(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, Norm::One, 1.0, sinv.as_ref(), xs.as_mut(), tol)?;
    x.copy_from(Col::<f64>::from_fn(n, |i| xs[(i, 0)]));
    Ok(Some(rcond))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    /// The post-array must satisfy S'S = (pre-array part)'(pre-array part):
    /// the information matrix after the step equals the one from the full QR.
    #[test]
    fn information_matrix_and_consistency() {
        let ainv = mat![[0.5, 0.2, 0.1], [0.3, 0.7, 0.2], [0.0, 0.4, 0.9]];
        let ainvb = mat![[1.0], [0.0], [0.0]];
        let c = mat![[1.0, 0.5, 0.2]];
        let rinv = mat![[2.0]];
        let mut sinv = mat![[1.0, 0.1, 0.0], [0.0, 1.5, 0.2], [0.0, 0.0, 0.8]];
        let mut qinv = mat![[1.2]];
        let mut x = col![0.1, -0.2, 0.3];
        let mut e = col![0.0];
        let rcond = fb01td(
            true,
            sinv.as_mut(),
            ainv.as_ref(),
            ainvb.as_ref(),
            Some(rinv.as_ref()),
            c.as_ref(),
            qinv.as_mut(),
            x.as_mut(),
            col![0.4].as_ref(),
            col![0.05].as_ref(),
            e.as_mut(),
            0.0,
        )
        .unwrap()
        .unwrap();
        assert!(rcond > 0.0 && rcond <= 1.0);
        // Pre-array first block column [Q; 0; S0 A^-1 B] and the [0; R C; S0 A^-1] column:
        // the Gram matrix of the full pre-array equals that of the post-array.
        let s0 = mat![[1.0, 0.1, 0.0], [0.0, 1.5, 0.2], [0.0, 0.0, 0.8]];
        let mut pre = Mat::<f64>::zeros(5, 4);
        pre[(0, 0)] = 1.2;
        for j in 0..3 {
            pre[(1, 1 + j)] = 2.0 * c[(0, j)];
        }
        let sa = &s0 * &ainv;
        let sb = &s0 * &ainvb;
        for i in 0..3 {
            pre[(2 + i, 0)] = sb[(i, 0)];
            for j in 0..3 {
                pre[(2 + i, 1 + j)] = sa[(i, j)];
            }
        }
        let g = pre.transpose() * &pre;
        let s = Mat::<f64>::from_fn(3, 3, |i, j| if i <= j { sinv[(i, j)] } else { 0.0 });
        let gs = s.transpose() * &s;
        // Schur complement of the (1,1) entry gives the information matrix.
        for i in 0..3 {
            for j in 0..3 {
                let want = g[(1 + i, 1 + j)] - g[(1 + i, 0)] * g[(0, 1 + j)] / g[(0, 0)];
                assert!((gs[(i, j)] - want).abs() < 1e-12);
            }
        }
        assert!((qinv[(0, 0)].abs() - g[(0, 0)].sqrt()).abs() < 1e-12);
    }
}
