//! SB10RD: H-infinity (sub)optimal controller from F and H (SSS-SB10RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dlange::{dlange, Norm};
use crate::la::dgetrf::dgetrf;
use crate::la::dgetri::dgetri;
use crate::la::dgetrs::dgetrs;
use crate::la::dpotrf::dpotrf;
use crate::la::level3::{dgemm, triangle};
use crate::s::sb10::check_dims;
use crate::types::{Diag, Trans, Uplo};
use faer::{Mat, MatRef};

/// Controller matrices returned by [`sb10rd`].
#[derive(Debug, Clone)]
pub struct Sb10rd {
    pub ak: Mat<f64>,
    pub bk: Mat<f64>,
    pub ck: Mat<f64>,
    pub dk: Mat<f64>,
}

const NOT_ADMISSIBLE: Error = Error::Computation { info: 1, reason: "the controller is not admissible (gamma too small)" };
const SINGULAR_P: Error = Error::Computation { info: 2, reason: "Im2 + Tu*D11HAT*Ty*D22 is singular" };

/// Solve `G*X = R` for symmetric `G`, failing with INFO = 1 when `G` is
/// singular or its estimated RCOND is below EPS (DSYTRF/DSYCON/DSYTRS step).
/// LU with partial pivoting replaces Bunch-Kaufman; the solution is the same
/// and the RCOND estimate is of the same quantity.
fn sym_solve(g: Mat<f64>, mut r: Mat<f64>) -> Result<Mat<f64>> {
    let mut lu = g;
    let anorm = dlange(Norm::One, lu.as_ref());
    let (ipiv, info) = dgetrf(lu.as_mut());
    if info.is_some() || dgecon(Norm::One, lu.as_ref(), anorm) < EPS {
        return Err(NOT_ADMISSIBLE);
    }
    dgetrs(Trans::No, lu.as_ref(), &ipiv, r.as_mut());
    Ok(r)
}

/// Purpose: SB10RD computes the H-infinity controller AK, BK, CK, DK from the
/// state feedback F and output injection H of SB10QD and the transforms TU, TY of SB10PD.
/// Rationale: Same formulas and factorization order as the Fortran.
/// Assumptions: Shapes: `a` n x n, `b` n x m, `c` np x n, `d` np x m, `f` m x n,
/// `h` n x np, `tu` ncon x ncon, `ty` nmeas x nmeas, `x`, `y` n x n.
/// Constraints: INFO = 1, 2 map to `Error::Computation`. The symmetric indefinite
/// solves use LU instead of DSYTRF, which affects only the RCOND < EPS threshold test.
/// Reference: Req: SSS-SB10RD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10rd(
    ncon: usize,
    nmeas: usize,
    gamma: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    f: MatRef<'_, f64>,
    h: MatRef<'_, f64>,
    tu: MatRef<'_, f64>,
    ty: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
) -> Result<Sb10rd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if !(gamma >= 0.0) {
        return Err(Error::IllegalArgument("GAMMA"));
    }
    let shape = |mat: MatRef<'_, f64>, r: usize, k: usize| mat.nrows() == r && mat.ncols() == k;
    for (ok, name) in [
        (shape(a, n, n), "A"),
        (shape(b, n, m), "B"),
        (shape(c, np, n), "C"),
        (shape(d, np, m), "D"),
        (shape(f, m, n), "F"),
        (shape(h, n, np), "H"),
        (shape(tu, m2, m2), "TU"),
        (shape(ty, np2, np2), "TY"),
        (shape(x, n, n), "X"),
        (shape(y, n, n), "Y"),
    ] {
        if !ok {
            return Err(Error::IllegalArgument(name));
        }
    }
    let mut out = Sb10rd { ak: Mat::zeros(n, n), bk: Mat::zeros(n, np2), ck: Mat::zeros(m2, n), dk: Mat::zeros(m2, np2) };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let (nd1, nd2) = (np1 - m2, m1 - np2);
    let g2 = gamma * gamma;

    // D11HAT, D21HAT'*D21HAT, D12HAT*D12HAT'.
    let mut d11h = Mat::from_fn(m2, np2, |i, j| -d[(nd1 + i, nd2 + j)]);
    let mut d21 = Mat::<f64>::identity(np2, np2);
    let mut d12 = Mat::<f64>::identity(m2, m2);
    let d1111 = d.submatrix(0, 0, nd1, nd2);
    let d1112 = d.submatrix(0, nd2, nd1, np2);
    let d1121 = d.submatrix(nd1, 0, m2, nd2);
    if nd1 > 0 {
        if nd2 == 0 {
            dgemm(Trans::Yes, Trans::No, -1.0 / g2, d1112, d1112, 1.0, d21.as_mut());
        } else {
            let mut gd = Mat::<f64>::identity(nd1, nd1) * g2;
            dgemm(Trans::No, Trans::Yes, -1.0, d1111, d1111, 1.0, gd.as_mut());
            let w2 = sym_solve(gd, d1112.to_owned())?;
            let mut w3 = Mat::<f64>::zeros(nd2, np2);
            dgemm(Trans::Yes, Trans::No, 1.0, d1111, w2.as_ref(), 0.0, w3.as_mut());
            dgemm(Trans::No, Trans::No, -1.0, d1121, w3.as_ref(), 1.0, d11h.as_mut());
            dgemm(Trans::Yes, Trans::No, -1.0, d1112, w2.as_ref(), 1.0, d21.as_mut());
            let mut gd = Mat::<f64>::identity(nd2, nd2) * g2;
            dgemm(Trans::Yes, Trans::No, -1.0, d1111, d1111, 1.0, gd.as_mut());
            let w2 = sym_solve(gd, d1121.transpose().to_owned())?;
            dgemm(Trans::No, Trans::No, -1.0, d1121, w2.as_ref(), 1.0, d12.as_mut());
        }
    } else if nd2 > 0 {
        dgemm(Trans::No, Trans::Yes, -1.0 / g2, d1121, d1121, 1.0, d12.as_mut());
    }
    if dpotrf(Uplo::Upper, d21.as_mut()).is_err() || dpotrf(Uplo::Lower, d12.as_mut()).is_err() {
        return Err(NOT_ADMISSIBLE);
    }
    let d21 = triangle(Uplo::Upper, Diag::NonUnit, d21.as_ref());

    // Z = In - Y*X/gamma^2 and its LU factorization.
    let mut z = Mat::<f64>::identity(n, n);
    dgemm(Trans::No, Trans::No, -1.0 / g2, y, x, 1.0, z.as_mut());
    let anorm = dlange(Norm::One, z.as_ref());
    let (zpiv, info) = dgetrf(z.as_mut());
    if info.is_some() || dgecon(Norm::One, z.as_ref(), anorm) < EPS {
        return Err(NOT_ADMISSIBLE);
    }
    // ((C2 + F12)*inv(Z))' and (F2*inv(Z))'.
    let mut cf = Mat::from_fn(n, np2, |j, i| c[(np1 + i, j)] + f[(nd2 + i, j)]);
    dgetrs(Trans::Yes, z.as_ref(), &zpiv, cf.as_mut());
    let mut c1h = f.subrows(m1, m2).transpose().to_owned();
    dgetrs(Trans::Yes, z.as_ref(), &zpiv, c1h.as_mut());
    dgemm(Trans::No, Trans::Yes, -1.0, cf.as_ref(), d11h.as_ref(), 1.0, c1h.as_mut());
    // CHAT = [Tu*C1HAT; -D21HAT*(C2 + F12)*inv(Z)].
    let mut chat = Mat::<f64>::zeros(m2 + np2, n);
    dgemm(Trans::No, Trans::Yes, 1.0, tu, c1h.as_ref(), 0.0, chat.as_mut().subrows_mut(0, m2));
    dgemm(Trans::No, Trans::Yes, -1.0, d21.as_ref(), cf.as_ref(), 0.0, chat.as_mut().subrows_mut(m2, np2));
    // AHAT = A + H*C + (B2 + H12)*C1HAT, B1HAT = -H2 + (B2 + H12)*D11HAT.
    let bh = Mat::from_fn(n, m2, |i, j| b[(i, m1 + j)] + h[(i, nd1 + j)]);
    out.ak.copy_from(a);
    dgemm(Trans::No, Trans::No, 1.0, h, c, 1.0, out.ak.as_mut());
    dgemm(Trans::No, Trans::Yes, 1.0, bh.as_ref(), c1h.as_ref(), 1.0, out.ak.as_mut());
    let mut b1h = h.subcols(np1, np2).to_owned();
    dgemm(Trans::No, Trans::No, 1.0, bh.as_ref(), d11h.as_ref(), -1.0, b1h.as_mut());
    let mut bhat1 = Mat::<f64>::zeros(n, np2);
    dgemm(Trans::No, Trans::No, 1.0, b1h.as_ref(), ty, 0.0, bhat1.as_mut());
    let mut tud = Mat::<f64>::zeros(m2, np2);
    dgemm(Trans::No, Trans::No, 1.0, tu, d11h.as_ref(), 0.0, tud.as_mut());
    let mut dk = Mat::<f64>::zeros(m2, np2);
    dgemm(Trans::No, Trans::No, 1.0, tud.as_ref(), ty, 0.0, dk.as_mut());
    // P = Im2 + Tu*D11HAT*Ty*D22.
    let d22 = d.submatrix(np1, m1, np2, m2);
    let mut p = Mat::<f64>::identity(m2, m2);
    dgemm(Trans::No, Trans::No, 1.0, dk.as_ref(), d22, 1.0, p.as_mut());
    let anorm = dlange(Norm::One, p.as_ref());
    let (ppiv, info) = dgetrf(p.as_mut());
    if info.is_some() || dgecon(Norm::One, p.as_ref(), anorm) < EPS {
        return Err(SINGULAR_P);
    }
    out.ck.copy_from(chat.as_ref().subrows(0, m2));
    dgetrs(Trans::No, p.as_ref(), &ppiv, out.ck.as_mut());
    // Q = Inp2 + D22*Tu*D11HAT*Ty.
    let mut q = Mat::<f64>::identity(np2, np2);
    dgemm(Trans::No, Trans::No, 1.0, d22, dk.as_ref(), 1.0, q.as_mut());
    let (qpiv, info) = dgetrf(q.as_mut());
    if info.is_some() {
        return Err(SINGULAR_P);
    }
    // [A1 A2], A1 = inv(Q)*D22, A2 = (inv(Ty) - inv(Q)*inv(Ty) - A1*Tu*D11HAT)*D21HAT.
    let mut a12 = Mat::<f64>::zeros(np2, m2 + np2);
    a12.as_mut().subcols_mut(0, m2).copy_from(d22);
    dgetrs(Trans::No, q.as_ref(), &qpiv, a12.as_mut().subcols_mut(0, m2));
    dgetri(q.as_mut(), &qpiv);
    let mut tyi = ty.to_owned();
    let (tpiv, _) = dgetrf(tyi.as_mut());
    dgetri(tyi.as_mut(), &tpiv);
    let mut a2 = tyi.clone();
    dgemm(Trans::No, Trans::No, -1.0, q.as_ref(), tyi.as_ref(), 1.0, a2.as_mut());
    dgemm(Trans::No, Trans::No, -1.0, a12.as_ref().subcols(0, m2), tud.as_ref(), 1.0, a2.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, a2.as_ref(), d21.as_ref(), 0.0, a12.as_mut().subcols_mut(m2, np2));
    let mut t = Mat::<f64>::zeros(np2, n);
    dgemm(Trans::No, Trans::No, 1.0, a12.as_ref(), chat.as_ref(), 0.0, t.as_mut());
    dgemm(Trans::No, Trans::No, -1.0, bhat1.as_ref(), t.as_ref(), 1.0, out.ak.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, bhat1.as_ref(), q.as_ref(), 0.0, out.bk.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, dk.as_ref(), q.as_ref(), 0.0, out.dk.as_mut());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// With D11 = 0, D22 = 0, TU = TY = I, X = Y = 0 the formulas reduce to
    /// AK = A + H*C + B2*F2 + H12*F2, BK = -H2, CK = F2, DK = 0.
    #[test]
    fn reduces_to_observer_controller() {
        // n = 2, m = 3 (m1 = 2, m2 = 1), np = 3 (np1 = 2, np2 = 1); nd1 = nd2 = 1.
        let a = mat![[-1.0, 1.0], [0.0, -2.0]];
        let b = mat![[1.0, 0.0, 1.0], [0.0, 1.0, 2.0]];
        let c = mat![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let mut d = Mat::<f64>::zeros(3, 3);
        d[(1, 2)] = 1.0;
        d[(2, 1)] = 1.0;
        let f = mat![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]];
        let h = mat![[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]];
        let (tu, ty) = (mat![[1.0]], mat![[1.0]]);
        let z = Mat::<f64>::zeros(2, 2);
        let r = sb10rd(1, 1, 2.0, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), f.as_ref(), h.as_ref(), tu.as_ref(), ty.as_ref(), z.as_ref(), z.as_ref()).unwrap();
        let f2 = f.as_ref().subrows(2, 1);
        let bh = Mat::from_fn(2, 1, |i, _| b[(i, 2)] + h[(i, 1)]);
        let ak: Mat<f64> = &a + &h * &c + &bh * f2;
        for i in 0..2 {
            for j in 0..2 {
                assert!((r.ak[(i, j)] - ak[(i, j)]).abs() < 1e-14);
            }
            assert!((r.bk[(i, 0)] + h[(i, 2)]).abs() < 1e-14);
            assert!((r.ck[(0, i)] - f2[(0, i)]).abs() < 1e-14);
        }
        assert_eq!(r.dk[(0, 0)], 0.0);
        // gamma too small: gamma^2*I - D1111*D1111' singular.
        let mut d2 = d.clone();
        d2[(0, 0)] = 2.0;
        let e = sb10rd(1, 1, 2.0, a.as_ref(), b.as_ref(), c.as_ref(), d2.as_ref(), f.as_ref(), h.as_ref(), tu.as_ref(), ty.as_ref(), z.as_ref(), z.as_ref());
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
        let e = sb10rd(1, 1, -1.0, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), f.as_ref(), h.as_ref(), tu.as_ref(), ty.as_ref(), z.as_ref(), z.as_ref());
        assert_eq!(e.unwrap_err(), Error::IllegalArgument("GAMMA"));
    }
}
