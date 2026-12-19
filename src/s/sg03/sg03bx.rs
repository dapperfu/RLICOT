//! SG03BX: Cholesky factor of a 2-by-2 generalized Lyapunov equation with a
//! complex conjugate eigenvalue pair (SSS-SG03BX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sg03by::sg03by;
use crate::error::{Error, Result};
use crate::la::dladiv::dladiv;
use crate::la::dlag2::dlag2;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlapy2::dlapy2;
use crate::types::{Dico, Trans};
use faer::{Mat, MatRef};

type M2 = [[f64; 2]; 2];
const Z2: M2 = [[0.0; 2]; 2];

fn mm(a: &M2, b: &M2) -> M2 {
    let mut c = Z2;
    for i in 0..2 {
        for j in 0..2 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    c
}

fn tr(a: &M2) -> M2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

/// `a + s b`.
fn add(a: &M2, b: &M2, s: f64) -> M2 {
    let mut c = *a;
    for i in 0..2 {
        for j in 0..2 {
            c[i][j] += s * b[i][j];
        }
    }
    c
}

fn mat(a: &M2) -> Mat<f64> {
    Mat::from_fn(2, 2, |i, j| a[i][j])
}

/// Complex Givens matrix `(QR, QI)` from an SG03BY rotation, as SG03BX builds it.
fn qmat(cr: f64, ci: f64, sr: f64, si: f64) -> (M2, M2) {
    ([[cr, sr], [-sr, cr]], [[-ci, -si], [-si, ci]])
}

/// Multiply row `r` of the complex matrix `(qr, qi)` by `xr + i xi`.
fn scale_row(qr: &mut M2, qi: &mut M2, r: usize, xr: f64, xi: f64) {
    for j in 0..2 {
        let (yr, yi) = (qr[r][j], qi[r][j]);
        qr[r][j] = xr * yr - xi * yi;
        qi[r][j] = xr * yi + xi * yr;
    }
}

/// Scale B(1,1), B(1,2) and B(2,2) of the reduced complex `B` by `s`.
fn scale_b(br: &mut M2, bi: &mut M2, s: f64) {
    br[0][0] *= s;
    br[0][1] *= s;
    bi[0][1] *= s;
    br[1][1] *= s;
}

/// Scale U(1,1), U(1,2) and the reduced `B` by `s`.
fn scale_ub(ur: &mut M2, ui: &mut M2, br: &mut M2, bi: &mut M2, s: f64) {
    ur[0][0] *= s;
    ur[0][1] *= s;
    ui[0][1] *= s;
    scale_b(br, bi, s);
}

/// Result of [`sg03bx`].
#[derive(Debug, Clone)]
pub struct Sg03bx {
    /// Upper triangular Cholesky factor `U` with non-negative diagonal.
    pub u: Mat<f64>,
    /// Scale factor, `0 < scale <= 1`, set to avoid overflow in `U`.
    pub scale: f64,
    /// `M1 = op(U) op(A) op(E)^-1 op(U)^-1`.
    pub m1: Mat<f64>,
    /// `M2 = op(B) op(E)^-1 op(U)^-1`.
    pub m2: Mat<f64>,
}

/// SG03BX: compute the upper triangular `U` with `X = op(U)' op(U)` solving
/// `op(A)' X op(E) + op(E)' X op(A) = -scale^2 op(B)' op(B)` (continuous) or
/// `op(A)' X op(A) - op(E)' X op(E) = -scale^2 op(B)' op(B)` (discrete),
/// together with the auxiliary matrices `M1` and `M2`.
///
/// `A`, `E`, `B` are 2-by-2; only the upper triangles of `E` and `B` are read.
/// The pencil `A - lambda E` must have a complex conjugate eigenvalue pair,
/// in the open right half plane (continuous; SLICOT's sign convention) or
/// inside the unit circle (discrete).
/// Errors: `Computation { info: 2 }` if the eigenvalues are not a complex pair,
/// `Computation { info: 3 }` if they are not stable (or `E` is singular).
/// Reference: Req: SSS-SG03BX, plans/20261218_173616_complete-slicot-port.md
pub fn sg03bx(dico: Dico, trans: Trans, a: MatRef<'_, f64>, e: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Sg03bx> {
    for (m, name) in [(a, "A"), (e, "E"), (b, "B")] {
        if m.nrows() != 2 || m.ncols() != 2 {
            return Err(Error::IllegalArgument(name));
        }
    }
    let istrns = trans == Trans::Yes;
    let iscont = dico == Dico::Continuous;
    let unstable = Err(Error::Computation { info: 3, reason: "the eigenvalues of A - lambda E are not stable" });

    let eps = dlamch(Mach::Precision);
    let smlnum = dlamch(Mach::SafeMin) / eps;
    let mut scale = 1.0;

    let mut aa = [[a[(0, 0)], a[(0, 1)]], [a[(1, 0)], a[(1, 1)]]];
    let mut ee = [[e[(0, 0)], e[(0, 1)]], [0.0, e[(1, 1)]]];
    let mut bb = [[b[(0, 0)], b[(0, 1)]], [0.0, b[(1, 1)]]];
    if istrns {
        // Transpose with respect to the anti-diagonal.
        for m in [&mut aa, &mut ee, &mut bb] {
            let v = m[0][0];
            m[0][0] = m[1][1];
            m[1][1] = v;
        }
    }

    // QZ step: eigenvalues LAMR +/- i LAMI of the pencil.
    let t = (eps * ee[0][0].abs().max(ee[0][1].abs()).max(ee[1][1].abs())).max(smlnum);
    if ee[0][0].abs().min(ee[1][1].abs()) < t {
        return unstable;
    }
    let (scale1, _, lamr, _, lami) = dlag2(aa, ee, smlnum * eps);
    if lami <= 0.0 {
        return Err(Error::Computation { info: 2, reason: "the eigenvalues of A - lambda E are not a complex conjugate pair" });
    }

    // Right transformation Q: A := Q A, E := Q E.
    let (cr, ci, sr, si, _) = sg03by(scale1 * aa[0][0] - ee[0][0] * lamr, -ee[0][0] * lami, scale1 * aa[1][0], 0.0);
    let (qr, qi) = qmat(cr, ci, sr, si);
    let mut ar = mm(&qr, &aa);
    let mut ai = mm(&qi, &aa);
    let mut er = mm(&qr, &ee);
    let mut ei = mm(&qi, &ee);

    // Left transformation Z: E := E Z (first row; the second becomes [0, l]).
    let (cr, ci, sr, si, l) = sg03by(er[1][1], ei[1][1], er[1][0], ei[1][0]);
    let mut zr = [[cr, sr], [-sr, cr]];
    let mut zi = [[ci, -si], [-si, -ci]];
    let (r0, i0) = (er[0], ei[0]);
    for j in 0..2 {
        er[0][j] = r0[0] * zr[0][j] + r0[1] * zr[1][j] - (i0[0] * zi[0][j] + i0[1] * zi[1][j]);
        ei[0][j] = r0[0] * zi[0][j] + r0[1] * zi[1][j] + (i0[0] * zr[0][j] + i0[1] * zr[1][j]);
    }
    er[1] = [0.0, l];
    ei[1] = [0.0, 0.0];

    // Make the diagonal of E real and positive (Z and E altered).
    let v = dlapy2(er[0][0], ei[0][0]);
    let (xr, xi) = dladiv(v, 0.0, er[0][0], ei[0][0]);
    er[0][0] = v;
    ei[0][0] = 0.0;
    for row in 0..2 {
        let (yr, yi) = (zr[row][0], zi[row][0]);
        zr[row][0] = xr * yr - xi * yi;
        zi[row][0] = xr * yi + xi * yr;
    }

    // A := A Z.
    let (tr_, ti_) = (add(&mm(&ar, &zr), &mm(&ai, &zi), -1.0), add(&mm(&ar, &zi), &mm(&ai, &zr), 1.0));
    ar = tr_;
    ai = ti_;

    // B := B Z, then its triangular QR factor with real non-negative diagonal.
    let mut br = mm(&bb, &zr);
    let mut bi = mm(&bb, &zi);
    let (cr, ci, sr, si, l) = sg03by(br[0][0], bi[0][0], br[1][0], bi[1][0]);
    let (mut qbr, mut qbi) = qmat(cr, ci, sr, si);
    let (c2r, c2i) = ([br[0][1], br[1][1]], [bi[0][1], bi[1][1]]);
    for row in 0..2 {
        br[row][1] = qbr[row][0] * c2r[0] + qbr[row][1] * c2r[1] - (qbi[row][0] * c2i[0] + qbi[row][1] * c2i[1]);
        bi[row][1] = qbi[row][0] * c2r[0] + qbi[row][1] * c2r[1] + (qbr[row][0] * c2i[0] + qbr[row][1] * c2i[1]);
    }
    br[0][0] = l;
    br[1][0] = 0.0;
    bi[0][0] = 0.0;
    bi[1][0] = 0.0;
    let v = dlapy2(br[1][1], bi[1][1]);
    if v >= (eps * br[0][0].max(dlapy2(br[0][1], bi[0][1]))).max(smlnum) {
        let (xr, xi) = dladiv(v, 0.0, br[1][1], bi[1][1]);
        br[1][1] = v;
        scale_row(&mut qbr, &mut qbi, 1, xr, xi);
    } else {
        br[1][1] = 0.0;
    }
    bi[1][1] = 0.0;

    // Cholesky factor of the reduced equation, scaled against overflow.
    let mut ur = Z2;
    let mut ui = Z2;

    // Step I: U(1,1).
    let v1 = if iscont {
        -2.0 * (ar[0][0] * er[0][0] + ai[0][0] * ei[0][0])
    } else {
        er[0][0].powi(2) + ei[0][0].powi(2) - ar[0][0].powi(2) - ai[0][0].powi(2)
    };
    if v1 <= 0.0 {
        return unstable;
    }
    let v1 = v1.sqrt();
    let t = 2.0 * br[0][0].abs() * smlnum;
    if t > v1 {
        let s1 = v1 / t;
        scale *= s1;
        scale_b(&mut br, &mut bi, s1);
    }
    ur[0][0] = br[0][0] / v1;

    // Step II: U(1,2).
    let t = (eps * br[1][1].max(dlapy2(br[0][1], bi[0][1]))).max(smlnum);
    if br[0][0].abs() >= t {
        let (mut xr, mut xi, mut yr, mut yi);
        if iscont {
            xr = ar[0][0] * er[0][1] + ai[0][0] * ei[0][1];
            xi = ai[0][0] * er[0][1] - ar[0][0] * ei[0][1];
            xr = xr + ar[0][1] * er[0][0] + ai[0][1] * ei[0][0];
            xi = xi - ai[0][1] * er[0][0] + ar[0][1] * ei[0][0];
            yr = ar[1][1] * er[0][0] + ai[1][1] * ei[0][0];
            yi = -ai[1][1] * er[0][0] + ar[1][1] * ei[0][0];
            yr = yr + er[1][1] * ar[0][0] + ei[1][1] * ai[0][0];
            yi = yi - ei[1][1] * ar[0][0] + er[1][1] * ai[0][0];
        } else {
            xr = ar[0][0] * ar[0][1] + ai[0][0] * ai[0][1];
            xi = ai[0][0] * ar[0][1] - ar[0][0] * ai[0][1];
            xr = xr - er[0][1] * er[0][0] - ei[0][1] * ei[0][0];
            xi = xi + ei[0][1] * er[0][0] - er[0][1] * ei[0][0];
            yr = ar[1][1] * ar[0][0] + ai[1][1] * ai[0][0];
            yi = -ai[1][1] * ar[0][0] + ar[1][1] * ai[0][0];
            yr = yr - er[1][1] * er[0][0] - ei[1][1] * ei[0][0];
            yi = yi + ei[1][1] * er[0][0] - er[1][1] * ei[0][0];
        }
        xr = -br[0][1] * v1 - xr * ur[0][0];
        xi = bi[0][1] * v1 - xi * ur[0][0];
        let t = 2.0 * dlapy2(xr, xi) * smlnum;
        if t > dlapy2(yr, yi) {
            let s1 = dlapy2(yr, yi) / t;
            scale *= s1;
            scale_b(&mut br, &mut bi, s1);
            ur[0][0] *= s1;
            xr *= s1;
            xi *= s1;
        }
        let (p, q) = dladiv(xr, xi, yr, yi);
        ur[0][1] = p;
        ui[0][1] = -q;
    }

    // Step III: U(2,2).
    let mut w;
    let v;
    if iscont {
        let mut xr = (er[0][1] * ur[0][0] + er[1][1] * ur[0][1] - ei[1][1] * ui[0][1]) * v1;
        let mut xi = (-ei[0][1] * ur[0][0] - er[1][1] * ui[0][1] - ei[1][1] * ur[0][1]) * v1;
        let t = 2.0 * dlapy2(xr, xi) * smlnum;
        if t > dlapy2(er[0][0], ei[0][0]) {
            let s1 = dlapy2(er[0][0], ei[0][0]) / t;
            scale *= s1;
            scale_ub(&mut ur, &mut ui, &mut br, &mut bi, s1);
            xr *= s1;
            xi *= s1;
        }
        let (yr, yi) = dladiv(xr, xi, er[0][0], -ei[0][0]);
        let yr = br[0][1] - yr;
        let yi = -bi[0][1] - yi;
        let vv = -2.0 * (ar[1][1] * er[1][1] + ai[1][1] * ei[1][1]);
        if vv <= 0.0 {
            return unstable;
        }
        v = vv.sqrt();
        w = dlapy2(dlapy2(br[1][1], bi[1][1]), dlapy2(yr, yi));
    } else {
        let xr = er[0][1] * ur[0][0] + er[1][1] * ur[0][1] - ei[1][1] * ui[0][1];
        let xi = -ei[0][1] * ur[0][0] - er[1][1] * ui[0][1] - ei[1][1] * ur[0][1];
        let yr = ar[0][1] * ur[0][0] + ar[1][1] * ur[0][1] - ai[1][1] * ui[0][1];
        let yi = -ai[0][1] * ur[0][0] - ar[1][1] * ui[0][1] - ai[1][1] * ur[0][1];
        let vv = er[1][1].powi(2) + ei[1][1].powi(2) - ar[1][1].powi(2) - ai[1][1].powi(2);
        if vv <= 0.0 {
            return unstable;
        }
        v = vv.sqrt();
        let mut t = [br[1][1], br[0][1], bi[0][1], xr, xi, yr, yi].iter().fold(0f64, |m, x| m.max(x.abs()));
        if t <= smlnum {
            t = 1.0;
        }
        w = (br[1][1] / t).powi(2) + (br[0][1] / t).powi(2) + (bi[0][1] / t).powi(2) - (xr / t).powi(2) - (xi / t).powi(2)
            + (yr / t).powi(2)
            + (yi / t).powi(2);
        if w < 0.0 {
            return unstable;
        }
        w = t * w.sqrt();
    }
    let t = 2.0 * w * smlnum;
    if t > v {
        let s1 = v / t;
        scale *= s1;
        scale_ub(&mut ur, &mut ui, &mut br, &mut bi, s1);
        w *= s1;
    }
    ur[1][1] = w / v;

    // M1 and M2 for the reduced equation.
    let (mut m1r, mut m1i, mut m2r, mut m2i) = (Z2, Z2, Z2, Z2);
    let (betar, betai) = dladiv(ar[0][0], ai[0][0], er[0][0], ei[0][0]);
    m1r[0][0] = betar;
    m1i[0][0] = betai;
    m1r[1][1] = betar;
    m1i[1][1] = -betai;
    let alpha;
    let (yr, yi);
    let (mut m2_12, mut m1_12) = ((0.0, 0.0), (0.0, 0.0));
    let m2_22;
    if iscont {
        alpha = (-2.0 * betar).sqrt();
        let vv = er[0][0] * er[1][1];
        let xr = (-br[0][0] * er[0][1] + er[0][0] * br[0][1]) / vv;
        let xi = (-br[0][0] * ei[0][1] + er[0][0] * bi[0][1]) / vv;
        yr = xr - alpha * ur[0][1];
        yi = -xi + alpha * ui[0][1];
        if yr != 0.0 || yi != 0.0 {
            m2_12 = (yr / ur[1][1], -yi / ur[1][1]);
            m2_22 = br[1][1] / (er[1][1] * ur[1][1]);
            m1_12 = (-alpha * m2_12.0, -alpha * m2_12.1);
        } else {
            m2_22 = alpha;
        }
    } else {
        let b11 = br[0][0] / er[0][0];
        let t = er[0][0] * er[1][1];
        let b12r = (er[0][0] * br[0][1] - br[0][0] * er[0][1]) / t;
        let b12i = (er[0][0] * bi[0][1] - br[0][0] * ei[0][1]) / t;
        let b22 = br[1][1] / er[1][1];
        let vb = dlapy2(betar, betai);
        alpha = ((1.0 - vb) * (1.0 + vb)).sqrt();
        let mut xr = (ai[0][0] * ei[0][1] - ar[0][0] * er[0][1]) / t + ar[0][1] / er[1][1];
        let mut xi = (ar[0][0] * ei[0][1] + ai[0][0] * er[0][1]) / t - ai[0][1] / er[1][1];
        xr = -2.0 * betai * b12i - b11 * xr;
        xi = -2.0 * betai * b12r - b11 * xi;
        let vv = 1.0 + (betai - betar) * (betai + betar);
        let ww = -2.0 * betai * betar;
        (yr, yi) = dladiv(xr, xi, vv, ww);
        if yr != 0.0 || yi != 0.0 {
            m2_12 = ((yr * betar - yi * betai) / ur[1][1], -(yi * betar + yr * betai) / ur[1][1]);
            m2_22 = b22 / ur[1][1];
            m1_12 = (-alpha * yr / ur[1][1], alpha * yi / ur[1][1]);
        } else {
            m2_22 = alpha;
        }
    }
    m2r[0][0] = alpha;
    (m2r[0][1], m2i[0][1]) = m2_12;
    m2r[1][1] = m2_22;
    (m1r[0][1], m1i[0][1]) = m1_12;

    // U := U Q (Z as workspace).
    zr = add(&mm(&ur, &qr), &mm(&ui, &qi), -1.0);
    zi = add(&mm(&ur, &qi), &mm(&ui, &qr), 1.0);

    // Triangular QR factor of U with real non-negative diagonal.
    let (cr, ci, sr, si, l) = sg03by(zr[0][0], zi[0][0], zr[1][0], zi[1][0]);
    let (mut qur, mut qui) = qmat(cr, ci, sr, si);
    let mut u = Z2;
    let mut uic = [0.0; 2];
    for row in 0..2 {
        u[row][1] = qur[row][0] * zr[0][1] + qur[row][1] * zr[1][1] - (qui[row][0] * zi[0][1] + qui[row][1] * zi[1][1]);
        uic[row] = qui[row][0] * zr[0][1] + qui[row][1] * zr[1][1] + (qur[row][0] * zi[0][1] + qur[row][1] * zi[1][1]);
    }
    u[0][0] = l;
    let v = dlapy2(u[1][1], uic[1]);
    if v != 0.0 {
        let (xr, xi) = dladiv(v, 0.0, u[1][1], uic[1]);
        scale_row(&mut qur, &mut qui, 1, xr, xi);
    }
    u[1][1] = v;

    // M1 := QU M1 QU^H, M2 := QB^H M2 QU^H (real parts).
    let (qurt, quit) = (tr(&qur), tr(&qui));
    let t_r = add(&mm(&m1r, &qurt), &mm(&m1i, &quit), 1.0);
    let t_i = add(&mm(&m1i, &qurt), &mm(&m1r, &quit), -1.0);
    let mut m1 = add(&mm(&qur, &t_r), &mm(&qui, &t_i), -1.0);
    let t_r = add(&mm(&m2r, &qurt), &mm(&m2i, &quit), 1.0);
    let t_i = add(&mm(&m2i, &qurt), &mm(&m2r, &quit), -1.0);
    let mut m2 = add(&mm(&tr(&qbr), &t_r), &mm(&tr(&qbi), &t_i), 1.0);

    if istrns {
        for m in [&mut u, &mut m1, &mut m2] {
            let v = m[0][0];
            m[0][0] = m[1][1];
            m[1][1] = v;
        }
    }
    Ok(Sg03bx { u: mat(&u), scale, m1: mat(&m1), m2: mat(&m2) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Residual of the Lyapunov equation in its op form, relative to |B'B|.
    fn residual(dico: Dico, trans: Trans, a: &Mat<f64>, e: &Mat<f64>, b: &Mat<f64>, r: &Sg03bx) -> f64 {
        let op = |m: &Mat<f64>| if trans == Trans::Yes { m.transpose().to_owned() } else { m.clone() };
        let (oa, oe, ob, ou) = (op(a), op(e), op(&b.clone()), op(&r.u));
        let x = ou.transpose() * &ou;
        let lhs = match dico {
            Dico::Continuous => oa.transpose() * &x * &oe + oe.transpose() * &x * &oa,
            Dico::Discrete => oa.transpose() * &x * &oa - oe.transpose() * &x * &oe,
        };
        let rhs = ob.transpose() * &ob * (-r.scale * r.scale);
        (lhs - rhs).norm_max() / (ob.transpose() * &ob).norm_max()
    }

    fn inv(m: &Mat<f64>) -> Mat<f64> {
        let d = m[(0, 0)] * m[(1, 1)] - m[(0, 1)] * m[(1, 0)];
        mat![[m[(1, 1)] / d, -m[(0, 1)] / d], [-m[(1, 0)] / d, m[(0, 0)] / d]]
    }

    /// M1 = op(U) op(A) op(E)^-1 op(U)^-1 and M2 = scale op(B) op(E)^-1 op(U)^-1
    /// (transposed for TRANS = 'T').
    fn check_m(trans: Trans, a: &Mat<f64>, e: &Mat<f64>, b: &Mat<f64>, r: &Sg03bx) {
        let op = |m: &Mat<f64>| if trans == Trans::Yes { m.transpose().to_owned() } else { m.clone() };
        let (oa, oe, ob, ou) = (op(a), op(e), op(b), op(&r.u));
        let (ei, ui) = (inv(&oe), inv(&ou));
        // For TRANS = 'T' SLICOT returns these products transposed, as SG03BU uses them.
        let (m1, m2) = (&ou * &oa * &ei * &ui, ob * &ei * &ui * r.scale);
        let (m1, m2) = if trans == Trans::Yes { (m1.transpose().to_owned(), m2.transpose().to_owned()) } else { (m1, m2) };
        let d1 = m1 - &r.m1;
        let d2 = m2 - &r.m2;
        assert!(d1.norm_max() < 1e-12, "M1 {d1:?}");
        assert!(d2.norm_max() < 1e-12, "M2 {d2:?}");
    }

    fn data() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        (mat![[-1.0, 2.0], [-3.0, -0.5]], mat![[2.0, 0.5], [0.0, 1.5]], mat![[1.0, 2.0], [0.0, 0.7]])
    }

    #[test]
    fn continuous_both_trans() {
        let (a, e, b) = data();
        for trans in [Trans::No, Trans::Yes] {
            let r = sg03bx(Dico::Continuous, trans, a.as_ref(), e.as_ref(), b.as_ref()).unwrap();
            assert!(residual(Dico::Continuous, trans, &a, &e, &b, &r) < 1e-13);
            assert!(r.u[(1, 0)] == 0.0 && r.u[(0, 0)] >= 0.0 && r.u[(1, 1)] >= 0.0);
            assert_eq!(r.scale, 1.0);
            check_m(trans, &a, &e, &b, &r);
        }
    }

    #[test]
    fn discrete_both_trans() {
        let (a, e, b) = data();
        let a = a * 0.4;
        for trans in [Trans::No, Trans::Yes] {
            let r = sg03bx(Dico::Discrete, trans, a.as_ref(), e.as_ref(), b.as_ref()).unwrap();
            assert!(residual(Dico::Discrete, trans, &a, &e, &b, &r) < 1e-13);
            assert!(r.u[(0, 0)] >= 0.0 && r.u[(1, 1)] >= 0.0);
            check_m(trans, &a, &e, &b, &r);
        }
    }

    #[test]
    fn errors() {
        let (a, e, b) = data();
        let real = mat![[-1.0, 0.0], [0.0, -2.0]];
        let info = |r: Result<Sg03bx>| match r {
            Err(Error::Computation { info, .. }) => info,
            _ => 0,
        };
        assert_eq!(info(sg03bx(Dico::Continuous, Trans::No, real.as_ref(), e.as_ref(), b.as_ref())), 2);
        let unstable = &a * -1.0;
        assert_eq!(info(sg03bx(Dico::Continuous, Trans::No, unstable.as_ref(), e.as_ref(), b.as_ref())), 3);
        assert_eq!(info(sg03bx(Dico::Discrete, Trans::No, a.as_ref(), e.as_ref(), b.as_ref())), 3);
        let bad = Mat::<f64>::zeros(3, 2);
        assert!(matches!(sg03bx(Dico::Continuous, Trans::No, bad.as_ref(), e.as_ref(), b.as_ref()), Err(Error::IllegalArgument("A"))));
    }
}
