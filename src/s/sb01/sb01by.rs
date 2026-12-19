//! SB01BY: pole placement for systems of order 1 or 2 (SSS-SB01BY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlanv2::dlanv2;
use crate::la::dlarfg::dlarfg;
use crate::la::dlasv2::dlasv2;
use faer::{Col, Mat, MatMut};

/// Apply `H = I - tau*(1;v)*(1;v)'` from the left to rows `r0..r0+1+v.len()`
/// of `f` (LAPACK DLATZM 'Left').
fn reflect_left(tau: f64, v: &[f64], f: &mut Mat<f64>, r0: usize) {
    if tau == 0.0 {
        return;
    }
    for j in 0..f.ncols() {
        let mut w = f[(r0, j)];
        for (k, vk) in v.iter().enumerate() {
            w += vk * f[(r0 + 1 + k, j)];
        }
        f[(r0, j)] -= tau * w;
        for (k, vk) in v.iter().enumerate() {
            f[(r0 + 1 + k, j)] -= tau * w * vk;
        }
    }
}

/// DLARFG on row `r` of `b`, columns `c0..`, storing `v` back in `b`.
fn row_reflector(b: &mut MatMut<'_, f64>, r: usize, c0: usize) -> (f64, Vec<f64>) {
    let m = b.ncols();
    let mut x = Col::from_fn(m - c0 - 1, |k| b[(r, c0 + 1 + k)]);
    let mut alpha = b[(r, c0)];
    let tau = dlarfg(&mut alpha, x.as_mut());
    b[(r, c0)] = alpha;
    for k in 0..x.nrows() {
        b[(r, c0 + 1 + k)] = x[k];
    }
    (tau, (0..x.nrows()).map(|k| x[k]).collect())
}

/// SB01BY: return the `m x n` state feedback `F` such that `A + B*F` has the
/// eigenvalues with sum `s` and product `p` (`n == 2`), or the eigenvalue `s`
/// (`n == 1`, `p` not used). `a` (`n x n`) and `b` (`n x m`) are overwritten
/// by intermediate results, as in the Fortran routine. `tol` is the absolute
/// tolerance for controllability. An uncontrollable `(A, B)` gives
/// `Error::Computation { info: 1 }`.
/// Rationale: the minimum-norm feedback depends on the exact reflectors,
/// rotations and Newton iteration, so the Fortran algorithm is ported as is.
/// Reference: Req: SSS-SB01BY, plans/20261218_173616_complete-slicot-port.md
pub fn sb01by(s: f64, p: f64, a: MatMut<'_, f64>, b: MatMut<'_, f64>, tol: f64) -> Result<Mat<f64>> {
    sb01by_rot(s, p, a, b, tol)?
        .map_err(|_| Error::Computation { info: 1, reason: "the pair (A,B) is uncontrollable" })
}

/// Purpose: SB01BY returning, for an uncontrollable pair, the values the
/// Fortran leaves in `F(1,1)` and `F(1,2)` (the rotation `(cu, -su)` when
/// `n == 2`; zeros when `n == 1`), which SB01BD uses to deflate the block.
/// Reference: Req: SSS-SB01BD, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn sb01by_rot(
    s: f64,
    p: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    tol: f64,
) -> Result<std::result::Result<Mat<f64>, [f64; 2]>> {
    let n = a.nrows();
    let m = b.ncols();
    if !(n == 1 || n == 2) || a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || m == 0 {
        return Err(Error::IllegalArgument("B"));
    }
    let mut f = Mat::<f64>::zeros(m, n);
    if n == 1 {
        let (tau1, v1) = if m > 1 { row_reflector(&mut b, 0, 0) } else { (0.0, vec![]) };
        let b1 = b[(0, 0)];
        if b1.abs() <= tol {
            return Ok(Err([0.0, 0.0]));
        }
        f[(0, 0)] = (s - a[(0, 0)]) / b1;
        if m > 1 {
            reflect_left(tau1, &v1, &mut f, 0);
        }
        return Ok(Ok(f));
    }
    let (b1, b21, b2, tau1, v1, tau2, v2);
    if m == 1 {
        b1 = b[(0, 0)];
        b21 = b[(1, 0)];
        b2 = 0.0;
        (tau1, v1, tau2, v2) = (0.0, vec![], 0.0, vec![]);
    } else {
        (tau1, v1) = row_reflector(&mut b, 0, 0);
        if tau1 != 0.0 {
            let mut w = b[(1, 0)];
            for (k, vk) in v1.iter().enumerate() {
                w += b[(1, 1 + k)] * vk;
            }
            b[(1, 0)] -= tau1 * w;
            for (k, vk) in v1.iter().enumerate() {
                b[(1, 1 + k)] -= tau1 * w * vk;
            }
        }
        b1 = b[(0, 0)];
        b21 = b[(1, 0)];
        (tau2, v2) = if m > 2 { row_reflector(&mut b, 1, 1) } else { (0.0, vec![]) };
        b2 = b[(1, 1)];
    }
    let sv = dlasv2(b1, b21, b2);
    let (cu, su) = (sv.csr, -sv.snr);
    let (cv, svv) = (sv.csl, sv.snl);
    let (b1, b2) = (sv.ssmax, sv.ssmin);
    // A1 = U'*A*U: rotate rows (x = row 2, y = row 1), then columns.
    for j in 0..2 {
        let (x, y) = (a[(1, j)], a[(0, j)]);
        a[(1, j)] = cu * x + su * y;
        a[(0, j)] = cu * y - su * x;
    }
    for i in 0..2 {
        let (x, y) = (a[(i, 1)], a[(i, 0)]);
        a[(i, 1)] = cu * x + su * y;
        a[(i, 0)] = cu * y - su * x;
    }
    let ir = (b2.abs() > tol) as u8 + (b1.abs() > tol) as u8;
    if ir == 0 || (ir == 1 && a[(1, 0)].abs() <= tol) {
        return Ok(Err([cu, -su]));
    }
    if b1 + b2 == b1 {
        f[(0, 0)] = (s - (a[(0, 0)] + a[(1, 1)])) / b1;
        f[(0, 1)] = -(a[(1, 1)] * (a[(1, 1)] - s) + a[(1, 0)] * a[(0, 1)] + p) / a[(1, 0)] / b1;
    } else {
        let z = (s - (a[(0, 0)] + a[(1, 1)])) / (b1 * b1 + b2 * b2);
        f[(0, 0)] = b1 * z;
        f[(1, 1)] = b2 * z;
        let x = a[(0, 0)] + b1 * f[(0, 0)];
        let c = x * (s - x) - p;
        let sig = if c >= 0.0 { 1.0 } else { -1.0 };
        let s12 = b1 / b2;
        let s21 = b2 / b1;
        let sch = dlanv2(0.0, 1.0, sig * s12 * c, a[(0, 1)] - sig * s12 * a[(1, 0)]);
        let mut r = if (sch.rt1r - a[(0, 1)]).abs() > (sch.rt2r - a[(0, 1)]).abs() { sch.rt2r } else { sch.rt1r };
        let c0 = -c * c;
        let c1 = c * a[(1, 0)];
        let c4 = s21 * s21;
        let c3 = -c4 * a[(0, 1)];
        let (dc0, dc2, dc3) = (c1, 3.0 * c3, 4.0 * c4);
        for _ in 0..10 {
            let x = c0 + r * (c1 + r * r * (c3 + r * c4));
            let y = dc0 + r * r * (dc2 + r * dc3);
            if y == 0.0 {
                break;
            }
            let rn = r - x / y;
            if r.abs() + (r - rn).abs() == r.abs() {
                break;
            }
            r = rn;
        }
        if r == 0.0 {
            r = f64::EPSILON * 0.5;
        }
        f[(0, 1)] = (r - a[(0, 1)]) / b1;
        f[(1, 0)] = (c / r - a[(1, 0)]) / b2;
    }
    // F1*U': rotate columns (x = col 1, y = col 2) over min(m, 2) rows.
    for i in 0..m.min(2) {
        let (x, y) = (f[(i, 0)], f[(i, 1)]);
        f[(i, 0)] = cu * x + su * y;
        f[(i, 1)] = cu * y - su * x;
    }
    if m == 1 {
        return Ok(Ok(f));
    }
    // V'*F1: rotate rows (x = row 2, y = row 1).
    for j in 0..2 {
        let (x, y) = (f[(1, j)], f[(0, j)]);
        f[(1, j)] = cv * x + svv * y;
        f[(0, j)] = cv * y - svv * x;
    }
    if m > 2 {
        reflect_left(tau2, &v2, &mut f, 1);
    }
    reflect_left(tau1, &v1, &mut f, 0);
    Ok(Ok(f))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn check(a: &Mat<f64>, b: &Mat<f64>, s: f64, p: f64) {
        let f = sb01by(s, p, a.clone().as_mut(), b.clone().as_mut(), 1e-10).unwrap();
        let c: Mat<f64> = a + b * &f;
        if a.nrows() == 1 {
            assert!((c[(0, 0)] - s).abs() < 1e-10);
        } else {
            assert!((c[(0, 0)] + c[(1, 1)] - s).abs() < 1e-10, "trace");
            assert!((c[(0, 0)] * c[(1, 1)] - c[(0, 1)] * c[(1, 0)] - p).abs() < 1e-10, "det");
        }
    }

    #[test]
    fn assigns_poles() {
        check(&mat![[2.0]], &mat![[3.0]], -1.0, 0.0);
        check(&mat![[2.0]], &mat![[1.0, -2.0, 0.5]], -1.0, 0.0);
        let a = mat![[1.0, 2.0], [-1.0, 3.0]];
        check(&a, &mat![[1.0], [0.5]], -3.0, 2.0);
        check(&a, &mat![[1.0, 0.3], [0.5, 2.0]], -3.0, 2.0);
        check(&a, &mat![[1.0, 0.3, -1.0], [0.5, 2.0, 0.7]], -2.0, 5.0);
        check(&a, &mat![[1.0, 2.0], [0.5, 1.0]], -2.0, 5.0); // rank-one B
    }

    #[test]
    fn uncontrollable() {
        let r = sb01by(-1.0, 1.0, mat![[1.0, 0.0], [0.0, 2.0]].as_mut(), mat![[1.0], [0.0]].as_mut(), 1e-10);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        let r = sb01by(-1.0, 0.0, mat![[1.0]].as_mut(), mat![[0.0, 0.0]].as_mut(), 1e-10);
        assert!(r.is_err());
    }
}
