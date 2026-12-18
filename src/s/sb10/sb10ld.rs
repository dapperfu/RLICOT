//! SB10LD: closed-loop system of a plant and a controller (SSS-SB10LD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetri::dgetri;
use crate::la::dlange::{dlange, Norm};
use crate::la::level3::dgemm;
use crate::types::Trans::No;
use faer::{Mat, MatRef};

/// Closed-loop matrices `(AC, BC, CC, DC)` returned by [`sb10ld`].
pub type ClosedLoop = (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>);

/// Identity minus `x * y`, with its inverse; `info` on singularity.
fn inv_i_minus(x: MatRef<'_, f64>, y: MatRef<'_, f64>, info: i32) -> Result<Mat<f64>> {
    let k = x.nrows();
    let mut w = Mat::<f64>::identity(k, k);
    dgemm(No, No, -1.0, x, y, 1.0, w.as_mut());
    let anorm = dlange(Norm::One, w.as_ref());
    let (ipiv, i2) = dgetrf(w.as_mut());
    let err = Error::Computation { info, reason: "matrix singular to working precision" };
    if i2.is_some() || dgecon(Norm::One, w.as_ref(), anorm) < EPS {
        return Err(err);
    }
    if dgetri(w.as_mut(), &ipiv).is_some() {
        return Err(err);
    }
    Ok(w)
}

/// SB10LD: closed-loop system G = [AC BC; CC DC] of the plant
/// P = [A B; C D] (B = [B1 B2], C = [C1; C2], NCON control inputs B2,
/// NMEAS measurements C2) with the controller K = [AK BK; CK DK].
///
/// AC is 2N-by-2N, BC 2N-by-(M-NCON), CC (NP-NMEAS)-by-2N, DC
/// (NP-NMEAS)-by-(M-NCON). When any of N, M, NP, M1, M2, NP1, NP2 is zero
/// nothing is computed and zero matrices are returned. INFO = 1 when
/// Inp2 - D22*DK and INFO = 2 when Im2 - DK*D22 is singular to working precision.
#[allow(clippy::too_many_arguments)]
pub fn sb10ld(
    ncon: usize,
    nmeas: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    ak: MatRef<'_, f64>,
    bk: MatRef<'_, f64>,
    ck: MatRef<'_, f64>,
    dk: MatRef<'_, f64>,
) -> Result<ClosedLoop> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    if ncon > m || nmeas > np || ncon > np - nmeas {
        return Err(Error::IllegalArgument("NCON"));
    }
    let (m1, m2, np1, np2) = (m - ncon, ncon, np - nmeas, nmeas);
    if np2 > m1 {
        return Err(Error::IllegalArgument("NMEAS"));
    }
    let checks = [
        (a.ncols() == n, "A"),
        (b.nrows() == n, "B"),
        (c.ncols() == n, "C"),
        (d.shape() == (np, m), "D"),
        (ak.shape() == (n, n), "AK"),
        (bk.shape() == (n, np2), "BK"),
        (ck.shape() == (m2, n), "CK"),
        (dk.shape() == (m2, np2), "DK"),
    ];
    if let Some(&(_, name)) = checks.iter().find(|(ok, _)| !ok) {
        return Err(Error::IllegalArgument(name));
    }
    let n2 = 2 * n;
    let mut ac = Mat::<f64>::zeros(n2, n2);
    let mut bc = Mat::<f64>::zeros(n2, m1);
    let mut cc = Mat::<f64>::zeros(np1, n2);
    let mut dc = Mat::<f64>::zeros(np1, m1);
    if n == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok((ac, bc, cc, dc));
    }
    let d11 = d.submatrix(0, 0, np1, m1);
    let d12 = d.submatrix(0, m1, np1, m2);
    let d21 = d.submatrix(np1, 0, np2, m1);
    let d22 = d.submatrix(np1, m1, np2, m2);
    let b1 = b.submatrix(0, 0, n, m1);
    let b2 = b.submatrix(0, m1, n, m2);
    let c1 = c.submatrix(0, 0, np1, n);
    let c2 = c.submatrix(np1, 0, np2, n);

    let w1 = inv_i_minus(d22, dk, 1)?;
    let w2 = inv_i_minus(dk, d22, 2)?;
    let mul = |x: MatRef<'_, f64>, y: MatRef<'_, f64>| {
        let mut z = Mat::<f64>::zeros(x.nrows(), y.ncols());
        dgemm(No, No, 1.0, x, y, 0.0, z.as_mut());
        z
    };
    let w3 = mul(w1.as_ref(), c2); // inv(Inp2 - D22 DK) C2
    let w4 = mul(dk, w3.as_ref()); // DK inv(..) C2
    let w5 = mul(w1.as_ref(), d21); // inv(..) D21
    let w6 = mul(dk, w5.as_ref()); // DK inv(..) D21
    let w7 = mul(w2.as_ref(), ck); // inv(Im2 - DK D22) CK
    let w8 = mul(d22, w7.as_ref()); // D22 inv(..) CK

    ac.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
    dgemm(No, No, 1.0, b2, w4.as_ref(), 1.0, ac.as_mut().submatrix_mut(0, 0, n, n));
    dgemm(No, No, 1.0, b2, w7.as_ref(), 0.0, ac.as_mut().submatrix_mut(0, n, n, n));
    dgemm(No, No, 1.0, bk, w3.as_ref(), 0.0, ac.as_mut().submatrix_mut(n, 0, n, n));
    ac.as_mut().submatrix_mut(n, n, n, n).copy_from(ak);
    dgemm(No, No, 1.0, bk, w8.as_ref(), 1.0, ac.as_mut().submatrix_mut(n, n, n, n));

    bc.as_mut().submatrix_mut(0, 0, n, m1).copy_from(b1);
    dgemm(No, No, 1.0, b2, w6.as_ref(), 1.0, bc.as_mut().submatrix_mut(0, 0, n, m1));
    dgemm(No, No, 1.0, bk, w5.as_ref(), 0.0, bc.as_mut().submatrix_mut(n, 0, n, m1));

    cc.as_mut().submatrix_mut(0, 0, np1, n).copy_from(c1);
    dgemm(No, No, 1.0, d12, w4.as_ref(), 1.0, cc.as_mut().submatrix_mut(0, 0, np1, n));
    dgemm(No, No, 1.0, d12, w7.as_ref(), 0.0, cc.as_mut().submatrix_mut(0, n, np1, n));

    dc.copy_from(d11);
    dgemm(No, No, 1.0, d12, w6.as_ref(), 1.0, dc.as_mut());
    Ok((ac, bc, cc, dc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_loop() {
        // N = 1, M = 2, NP = 2, one control and one measurement.
        let a = mat![[-1.0]];
        let b = mat![[1.0, 2.0]];
        let c = mat![[3.0], [4.0]];
        let d = mat![[0.5, 1.0], [1.0, 0.5]];
        let (ak, bk, ck, dk) = (mat![[-2.0]], mat![[1.0]], mat![[1.0]], mat![[1.0]]);
        let (ac, bc, cc, dc) = sb10ld(1, 1, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(),
            ak.as_ref(), bk.as_ref(), ck.as_ref(), dk.as_ref()).unwrap();
        // inv(1 - 0.5) = 2 for both loops.
        let e = [[-1.0 + 2.0 * 8.0, 2.0 * 2.0], [8.0, -2.0 + 0.5 * 2.0]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((ac[(i, j)] - e[i][j]).abs() < 1e-13);
            }
        }
        assert!((bc[(0, 0)] - (1.0 + 2.0 * 2.0)).abs() < 1e-13);
        assert!((bc[(1, 0)] - 2.0).abs() < 1e-13);
        assert!((cc[(0, 0)] - 11.0).abs() < 1e-13 && (cc[(0, 1)] - 2.0).abs() < 1e-13);
        assert!((dc[(0, 0)] - 2.5).abs() < 1e-13);
        let dk = mat![[2.0]];
        let r = sb10ld(1, 1, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(),
            ak.as_ref(), bk.as_ref(), ck.as_ref(), dk.as_ref());
        assert_eq!(r.unwrap_err(), Error::Computation { info: 1, reason: "matrix singular to working precision" });
    }
}
