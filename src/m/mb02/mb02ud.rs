//! MB02UD: minimum norm least squares solution of `op(R)*X = alpha*B` or
//! `X*op(R) = alpha*B` with upper triangular, possibly rank deficient R,
//! by SVD (SSS-MB02UD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::level3::dgemm;
use crate::m::mb01::{mb01sd, ScaleJob};
use crate::m::mb03::mb03ud;
use crate::types::{Side, Trans};
use faer::{Mat, MatMut};

/// Purpose: solve `op(R)*X = alpha*B` (`Side::Left`, L = m) or
/// `X*op(R) = alpha*B` (`Side::Right`, L = n) in the minimum norm least
/// squares sense using `R = Q*S*P'`.
/// Rationale: the SVD comes from MB03UD; the Fortran BLAS-3 product
/// sequence is kept (results agree at tolerance level with the BLAS-2 path).
/// Reference: Req: SSS-MB02UD, plans/20261218_173616_complete-slicot-port.md
///
/// `factored == false` (FACT = 'N'): `r` holds R (upper triangle), `q`, `sv`
/// and `rp` need not be set; `rcond` (<= 1; <= 0 means EPS) sets the rank,
/// which is returned. On exit `r` holds P' (first rank rows scaled by
/// inv(S) when `pinv`), `q` holds Q, `sv` the reciprocals of the first rank
/// singular values followed by the rest, and `rp` pinv(R) when `pinv` and
/// rank > 0. `factored == true` (FACT = 'F'): those arrays hold the
/// factorization, `rank` is used and `rcond` is not. `rp` is not
/// referenced (may be 0x0) when `!pinv`. `b` (m x n) need not be set when
/// `alpha == 0`; on exit it holds X when rank > 0.
#[allow(clippy::too_many_arguments)]
pub fn mb02ud(
    factored: bool,
    side: Side,
    trans: Trans,
    pinv: bool,
    alpha: f64,
    rcond: f64,
    rank: usize,
    mut r: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    sv: &mut [f64],
    mut b: MatMut<'_, f64>,
    mut rp: MatMut<'_, f64>,
) -> Result<usize> {
    let (m, n) = (b.nrows(), b.ncols());
    let left = match side {
        Side::Left => true,
        Side::Right => false,
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    };
    let tran = trans == Trans::Yes;
    let l = if left { m } else { n };
    if !factored && rcond > 1.0 {
        return Err(Error::IllegalArgument("RCOND"));
    }
    if factored && rank > l {
        return Err(Error::IllegalArgument("RANK"));
    }
    if r.nrows() != l || r.ncols() != l {
        return Err(Error::IllegalArgument("R"));
    }
    if q.nrows() != l || q.ncols() != l {
        return Err(Error::IllegalArgument("Q"));
    }
    if sv.len() != l {
        return Err(Error::IllegalArgument("SV"));
    }
    if pinv && (rp.nrows() != l || rp.ncols() != l) {
        return Err(Error::IllegalArgument("RP"));
    }
    if l == 0 {
        return Ok(if factored { rank } else { 0 });
    }
    let mut rank = rank;
    if !factored {
        let (s, qq) = mb03ud(true, true, r.as_mut())?;
        q.copy_from(qq.unwrap());
        sv.copy_from_slice(&s);
        let mut toll = if rcond <= 0.0 { dlamch(Mach::Precision) } else { rcond };
        toll = (toll * sv[0]).max(dlamch(Mach::SafeMin));
        rank = sv.iter().position(|&s| toll > s).unwrap_or(l);
        for s in sv.iter_mut().take(rank) {
            *s = 1.0 / *s;
        }
        if pinv && rank > 0 {
            mb01sd(ScaleJob::Rows, r.as_mut().subrows_mut(0, rank), &sv[..rank], &[])?;
            dgemm(Trans::Yes, Trans::Yes, 1.0, r.as_ref().subrows(0, rank), q.as_ref().subcols(0, rank), 0.0, rp.as_mut());
        }
    }
    if m.min(n) == 0 || rank == 0 {
        return Ok(rank);
    }
    if alpha == 0.0 {
        b.fill(0.0);
        return Ok(rank);
    }
    let svr = &sv[..rank];
    let mut w = Mat::<f64>::zeros(m, n);
    if pinv {
        if left {
            dgemm(trans, Trans::No, alpha, rp.as_ref(), b.as_ref(), 0.0, w.as_mut());
        } else {
            dgemm(Trans::No, trans, alpha, b.as_ref(), rp.as_ref(), 0.0, w.as_mut());
        }
        b.copy_from(&w);
    } else if left {
        if tran {
            // alpha*Q*pinv(S)'*P'*B
            dgemm(Trans::No, Trans::No, alpha, r.as_ref(), b.as_ref(), 0.0, w.as_mut());
            mb01sd(ScaleJob::Rows, w.as_mut().subrows_mut(0, rank), svr, &[])?;
            dgemm(Trans::No, Trans::No, 1.0, q.as_ref().subcols(0, rank), w.as_ref().subrows(0, rank), 0.0, b.as_mut());
        } else {
            // alpha*P*pinv(S)*Q'*B
            dgemm(Trans::Yes, Trans::No, alpha, q.as_ref(), b.as_ref(), 0.0, w.as_mut());
            mb01sd(ScaleJob::Rows, w.as_mut().subrows_mut(0, rank), svr, &[])?;
            dgemm(Trans::Yes, Trans::No, 1.0, r.as_ref().subrows(0, rank), w.as_ref().subrows(0, rank), 0.0, b.as_mut());
        }
    } else if tran {
        // alpha*B*Q*pinv(S)'*P'
        dgemm(Trans::No, Trans::No, alpha, b.as_ref(), q.as_ref(), 0.0, w.as_mut());
        mb01sd(ScaleJob::Columns, w.as_mut().subcols_mut(0, rank), &[], svr)?;
        dgemm(Trans::No, Trans::No, 1.0, w.as_ref().subcols(0, rank), r.as_ref().subrows(0, rank), 0.0, b.as_mut());
    } else {
        // alpha*B*P*pinv(S)*Q'
        dgemm(Trans::No, Trans::Yes, alpha, b.as_ref(), r.as_ref(), 0.0, w.as_mut());
        mb01sd(ScaleJob::Columns, w.as_mut().subcols_mut(0, rank), &[], svr)?;
        dgemm(Trans::No, Trans::Yes, 1.0, w.as_ref().subcols(0, rank), q.as_ref().subcols(0, rank), 0.0, b.as_mut());
    }
    Ok(rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn close(a: &Mat<f64>, b: &Mat<f64>) {
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((a[(i, j)] - b[(i, j)]).abs() < 1e-12, "{i} {j}");
            }
        }
    }

    #[test]
    fn nonsingular_all_modes() {
        let r0 = mat![[2.0, 1.0, -1.0], [0.0, 3.0, 2.0], [0.0, 0.0, 4.0]];
        let x0 = mat![[1.0, -2.0], [0.5, 3.0], [-1.0, 2.0]];
        for left in [true, false] {
            for tran in [Trans::No, Trans::Yes] {
                for pinv in [false, true] {
                    let opr: Mat<f64> = if tran == Trans::Yes { r0.transpose().to_owned() } else { r0.clone() };
                    let (side, x) = if left { (Side::Left, x0.clone()) } else { (Side::Right, x0.transpose().to_owned()) };
                    let mut b: Mat<f64> = if left { &opr * &x } else { &x * &opr };
                    b *= faer::Scale(0.5);
                    let mut r = r0.clone();
                    let mut q = Mat::<f64>::zeros(3, 3);
                    let mut rp = Mat::<f64>::zeros(3, 3);
                    let mut sv = vec![0.0; 3];
                    let rk = mb02ud(false, side, tran, pinv, 2.0, 0.0, 0, r.as_mut(), q.as_mut(), &mut sv, b.as_mut(), rp.as_mut()).unwrap();
                    assert_eq!(rk, 3);
                    close(&b, &x);
                    // Reuse the factorization.
                    let mut b2: Mat<f64> = if left { &opr * &x } else { &x * &opr };
                    mb02ud(true, side, tran, pinv, 1.0, 0.0, rk, r.as_mut(), q.as_mut(), &mut sv, b2.as_mut(), rp.as_mut()).unwrap();
                    close(&b2, &x);
                }
            }
        }
    }

    #[test]
    fn rank_deficient_minimum_norm() {
        // R = diag(2, 0): minimum norm solution of R x = b is [b0/2, 0].
        let mut r = mat![[2.0, 0.0], [0.0, 0.0]];
        let mut q = Mat::<f64>::zeros(2, 2);
        let mut rp = Mat::<f64>::zeros(2, 2);
        let mut sv = vec![0.0; 2];
        let mut b = mat![[4.0], [7.0]];
        let rk = mb02ud(false, Side::Left, Trans::No, true, 1.0, 0.0, 0, r.as_mut(), q.as_mut(), &mut sv, b.as_mut(), rp.as_mut()).unwrap();
        assert_eq!(rk, 1);
        assert!((b[(0, 0)] - 2.0).abs() < 1e-14 && b[(1, 0)].abs() < 1e-14);
        assert!((rp[(0, 0)] - 0.5).abs() < 1e-14 && rp[(1, 1)].abs() < 1e-14);
        assert!((sv[0] - 0.5).abs() < 1e-14 && sv[1] == 0.0);
        assert!(mb02ud(false, Side::Left, Trans::No, false, 1.0, 2.0, 0, r.as_mut(), q.as_mut(), &mut sv, b.as_mut(), rp.as_mut()).is_err());
    }
}
