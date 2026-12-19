//! SB03OY: Cholesky factor of a 2-by-2 Lyapunov solution with complex
//! eigenvalues (SSS-SB03OY).

use super::sb03ov::sb03ov;
use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dlanv2::dlanv2;
use crate::la::dlapy3::dlapy3;
use crate::types::Trans;
use faer::{Mat, MatMut};

/// Output of [`sb03oy`].
#[derive(Debug, Clone)]
pub struct Sb03oy {
    /// Upper triangular `A` with `A*U = scale^2*R` (no transpose) or
    /// `U*A = scale^2*R` (transpose).
    pub a: Mat<f64>,
    /// Scale factor, `<= 1`, preventing overflow in `X`.
    pub scale: f64,
    /// Fortran INFO = 1: the equation was nearly singular and perturbed values were used.
    pub perturbed: bool,
}

fn dlapy2(x: f64, y: f64) -> f64 {
    let (xa, ya) = (x.abs(), y.abs());
    let w = xa.max(ya);
    let z = xa.min(ya);
    if z == 0.0 || w > f64::MAX {
        w
    } else {
        w * (1.0 + (z / w) * (z / w)).sqrt()
    }
}

fn sign(a: f64, b: f64) -> f64 {
    if b >= 0.0 {
        a.abs()
    } else {
        -a.abs()
    }
}

/// SB03OY: solve for the upper triangular Cholesky factor `U` of `X`,
/// `op(U)'*op(U) = X`, of the 2-by-2 continuous-time
/// `op(S)'*X + X*op(S) = -isgn*scale^2*op(R)'*op(R)` (`discr = false`) or
/// discrete-time `op(S)'*X*op(S) - X = -isgn*scale^2*op(R)'*op(R)`
/// (`discr = true`) Lyapunov equation, `S` having complex conjugate eigenvalues.
///
/// On exit `s` holds `B` with `B*U = U*S` (or `U*B = S*U` when
/// `ltrans = Trans::Yes`) and `r` holds `U`; `r[(1,0)]` is not referenced.
/// Errors: INFO = 2 (`isgn*S` not stable / `S` not convergent or not
/// completely divergent) and INFO = 4 (`S` has real eigenvalues).
///
/// Purpose: 2-by-2 block kernel of the Hammarling Lyapunov solvers.
/// Rationale: Ported faithfully; the output form of U, B and A is used by callers.
/// Reference: Req: SSS-SB03OY, plans/20261218_173616_complete-slicot-port.md
pub fn sb03oy(
    discr: bool,
    ltrans: Trans,
    isgn: i32,
    mut s: MatMut<'_, f64>,
    mut r: MatMut<'_, f64>,
) -> Result<Sb03oy> {
    if isgn != 1 && isgn != -1 {
        return Err(Error::IllegalArgument("ISGN"));
    }
    if s.nrows() != 2 || s.ncols() != 2 {
        return Err(Error::IllegalArgument("S"));
    }
    if r.nrows() != 2 || r.ncols() != 2 {
        return Err(Error::IllegalArgument("R"));
    }
    let lt = ltrans == Trans::Yes;
    let mut info1 = false;
    let sgn = isgn as f64;
    let (s11, s12, s21, s22) = (s[(0, 0)], s[(0, 1)], s[(1, 0)], s[(1, 1)]);
    let eps = PRECISION;
    let smlnum = SAFE_MIN * 4.0 / eps;
    let bignum = 1.0 / smlnum;
    let smin = smlnum.max(eps * s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs()));
    let mut scale = 1.0;

    let d = dlanv2(s11, s12, s21, s22);
    if d.rt1i == 0.0 {
        return Err(Error::Computation { info: 4, reason: "S has real eigenvalues" });
    }
    let (e1, e2) = (d.rt2r, d.rt2i);
    let mut absb = dlapy2(e1, e2);
    let unstable = if discr { sgn * (absb - 1.0) >= 0.0 } else { sgn * e1 >= 0.0 };
    if unstable {
        return Err(Error::Computation {
            info: 2,
            reason: "ISGN*S not stable, or S not convergent / completely divergent",
        });
    }

    let mut temp = [s[(0, 0)] - e1, if lt { -e2 } else { e2 }];
    let (csq, snq) = sb03ov(&mut temp, s[(1, 0)]);

    let temp = [csq[0] * s[(0, 1)] - snq * s[(0, 0)], csq[1] * s[(0, 1)]];
    let tempr = csq[0] * s[(1, 1)] - snq * s[(1, 0)];
    let tempi = csq[1] * s[(1, 1)];
    let t = [
        csq[0] * temp[0] - csq[1] * temp[1] + snq * tempr,
        csq[0] * temp[1] + csq[1] * temp[0] + snq * tempi,
    ];

    let (csp, snp, mut p1, mut p2, p3r, p3i);
    if lt {
        let mut tp = [csq[0] * r[(1, 1)] - snq * r[(0, 1)], -csq[1] * r[(1, 1)]];
        let (c, sn) = sb03ov(&mut tp, -snq * r[(0, 0)]);
        csp = c;
        snp = sn;
        p1 = tp[0];
        let tm = [csq[0] * r[(0, 1)] + snq * r[(1, 1)], -csq[1] * r[(0, 1)]];
        let tr = csq[0] * r[(0, 0)];
        let ti = -csq[1] * r[(0, 0)];
        p2 = [
            csp[0] * tm[0] - csp[1] * tm[1] + snp * tr,
            -csp[0] * tm[1] - csp[1] * tm[0] - snp * ti,
        ];
        p3r = csp[0] * tr + csp[1] * ti - snp * tm[0];
        p3i = csp[0] * ti - csp[1] * tr - snp * tm[1];
    } else {
        let mut tp = [csq[0] * r[(0, 0)] + snq * r[(0, 1)], csq[1] * r[(0, 0)]];
        let (c, sn) = sb03ov(&mut tp, snq * r[(1, 1)]);
        csp = c;
        snp = sn;
        p1 = tp[0];
        let tm = [csq[0] * r[(0, 1)] - snq * r[(0, 0)], csq[1] * r[(0, 1)]];
        let tr = csq[0] * r[(1, 1)];
        let ti = csq[1] * r[(1, 1)];
        p2 = [
            csp[0] * tm[0] - csp[1] * tm[1] + snp * tr,
            csp[0] * tm[1] + csp[1] * tm[0] + snp * ti,
        ];
        p3r = csp[0] * tr + csp[1] * ti - snp * tm[0];
        p3i = csp[1] * tr - csp[0] * ti + snp * tm[1];
    }

    let mut p3;
    let dp;
    if p3i == 0.0 {
        p3 = p3r.abs();
        dp = [sign(1.0, p3r), 0.0];
    } else {
        p3 = dlapy2(p3r, p3i);
        dp = [p3r / p3, -p3i / p3];
    }

    let mut alpha = if discr {
        ((1.0 - absb).abs() * (1.0 + absb)).sqrt()
    } else {
        (2.0 * e1).abs().sqrt()
    };
    if alpha < smin {
        alpha = smin;
        info1 = true;
    }
    // Overflow guard: scaling factor for a quantity of size `abst` divided by `den`.
    let guard = |den: f64, abst: f64| -> f64 {
        if den < 1.0 && abst > 1.0 && abst > bignum * den {
            1.0 / abst
        } else {
            1.0
        }
    };
    let sc = guard(alpha, p1.abs());
    if sc != 1.0 {
        p1 *= sc;
        p2 = [sc * p2[0], sc * p2[1]];
        p3 *= sc;
        scale *= sc;
    }
    let mut v1 = p1 / alpha;
    let mut v2;
    let y;

    if discr {
        let g = [(1.0 - e1) * (1.0 + e1) + e2 * e2, -2.0 * e1 * e2];
        let mut absg = dlapy2(g[0], g[1]);
        if absg < smin {
            absg = smin;
            info1 = true;
        }
        let mut tm = [
            sgn * alpha * p2[0] + v1 * (e1 * t[0] - e2 * t[1]),
            sgn * alpha * p2[1] + v1 * (e1 * t[1] + e2 * t[0]),
        ];
        let sc = guard(absg, tm[0].abs().max(tm[1].abs()));
        if sc != 1.0 {
            v1 *= sc;
            tm = [sc * tm[0], sc * tm[1]];
            p1 *= sc;
            p2 = [sc * p2[0], sc * p2[1]];
            p3 *= sc;
            scale *= sc;
        }
        tm = [tm[0] / absg, tm[1] / absg];

        v2 = [g[0] * tm[0] + g[1] * tm[1], g[0] * tm[1] - g[1] * tm[0]];
        let sc = guard(absg, v2[0].abs().max(v2[1].abs()));
        if sc != 1.0 {
            v1 *= sc;
            v2 = [sc * v2[0], sc * v2[1]];
            p1 *= sc;
            p2 = [sc * p2[0], sc * p2[1]];
            p3 *= sc;
            scale *= sc;
        }
        v2 = [v2[0] / absg, v2[1] / absg];

        tm = [p1 * t[0] - 2.0 * e2 * p2[1], p1 * t[1] + 2.0 * e2 * p2[0]];
        let sc = guard(absg, tm[0].abs().max(tm[1].abs()));
        if sc != 1.0 {
            tm = [sc * tm[0], sc * tm[1]];
            v1 *= sc;
            v2 = [sc * v2[0], sc * v2[1]];
            p3 *= sc;
            scale *= sc;
        }
        tm = [tm[0] / absg, tm[1] / absg];

        let mut yy = [-(g[0] * tm[0] + g[1] * tm[1]), -(g[0] * tm[1] - g[1] * tm[0])];
        let sc = guard(absg, yy[0].abs().max(yy[1].abs()));
        if sc != 1.0 {
            yy = [sc * yy[0], sc * yy[1]];
            v1 *= sc;
            v2 = [sc * v2[0], sc * v2[1]];
            p3 *= sc;
            scale *= sc;
        }
        y = [yy[0] / absg, yy[1] / absg];
    } else {
        if absb < smin {
            absb = smin;
            info1 = true;
        }
        let mut tm = [sgn * alpha * p2[0] + v1 * t[0], sgn * alpha * p2[1] + v1 * t[1]];
        let sc = guard(absb, tm[0].abs().max(tm[1].abs()));
        if sc != 1.0 {
            v1 *= sc;
            tm = [sc * tm[0], sc * tm[1]];
            p2 = [sc * p2[0], sc * p2[1]];
            p3 *= sc;
            scale *= sc;
        }
        tm = [tm[0] / (2.0 * absb), tm[1] / (2.0 * absb)];
        v2 = [-(e1 * tm[0] + e2 * tm[1]), -(e1 * tm[1] - e2 * tm[0])];
        let sc = guard(absb, v2[0].abs().max(v2[1].abs()));
        if sc != 1.0 {
            v1 *= sc;
            v2 = [sc * v2[0], sc * v2[1]];
            p2 = [sc * p2[0], sc * p2[1]];
            p3 *= sc;
            scale *= sc;
        }
        v2 = [v2[0] / absb, v2[1] / absb];
        y = [p2[0] - alpha * v2[0], p2[1] - alpha * v2[1]];
    }

    let mut v3 = dlapy3(p3, y[0], y[1]);
    let sc = guard(alpha, v3);
    if sc != 1.0 {
        v1 *= sc;
        v2 = [sc * v2[0], sc * v2[1]];
        v3 *= sc;
        p3 *= sc;
        scale *= sc;
    }
    v3 /= alpha;

    let (cst, snt, dt);
    if lt {
        // X = conjg(Qhat')*v11; u11 from the RQ factorization of X.
        let x11 = [csq[0] * v3, csq[1] * v3];
        let x21 = snq * v3;
        let x12 = [csq[0] * v2[0] + csq[1] * v2[1] - snq * v1, -csq[0] * v2[1] + csq[1] * v2[0]];
        // The conjugate of X22 is taken.
        let mut x22 = [csq[0] * v1 + snq * v2[0], csq[1] * v1 + snq * v2[1]];
        let (c, sn) = sb03ov(&mut x22, x21);
        cst = c;
        snt = sn;
        r[(1, 1)] = x22[0];
        r[(0, 1)] = cst[0] * x12[0] - cst[1] * x12[1] + snt * x11[0];
        let tr = cst[0] * x11[0] + cst[1] * x11[1] - snt * x12[0];
        let ti = cst[0] * x11[1] - cst[1] * x11[0] - snt * x12[1];
        if ti == 0.0 {
            r[(0, 0)] = tr.abs();
            dt = [sign(1.0, tr), 0.0];
        } else {
            let m = dlapy2(tr, ti);
            r[(0, 0)] = m;
            dt = [tr / m, -ti / m];
        }
    } else {
        // X = v11*conjg(Qhat'); u11 from the QR factorization of X.
        let mut x11 = [csq[0] * v1 - snq * v2[0], -csq[1] * v1 + snq * v2[1]];
        let x21 = -snq * v3;
        let x12 = [csq[0] * v2[0] + csq[1] * v2[1] + snq * v1, -csq[0] * v2[1] + csq[1] * v2[0]];
        let x22 = [csq[0] * v3, csq[1] * v3];
        let (c, sn) = sb03ov(&mut x11, x21);
        cst = c;
        snt = sn;
        r[(0, 0)] = x11[0];
        r[(0, 1)] = cst[0] * x12[0] + cst[1] * x12[1] + snt * x22[0];
        let tr = cst[0] * x22[0] - cst[1] * x22[1] - snt * x12[0];
        let ti = cst[0] * x22[1] + cst[1] * x22[0] - snt * x12[1];
        if ti == 0.0 {
            r[(1, 1)] = tr.abs();
            dt = [sign(1.0, tr), 0.0];
        } else {
            let m = dlapy2(tr, ti);
            r[(1, 1)] = m;
            dt = [tr / m, -ti / m];
        }
    }

    // delta, eta and gamma of (6.21) or (10.26).
    let (mut delta, gamma, eta);
    if y[0] == 0.0 && y[1] == 0.0 {
        delta = [0.0, 0.0];
        gamma = [0.0, 0.0];
        eta = alpha;
    } else {
        delta = [y[0] / v3, y[1] / v3];
        gamma = [-alpha * delta[0], -alpha * delta[1]];
        eta = p3 / v3;
        if discr {
            delta = [e1 * delta[0] - e2 * delta[1], e1 * delta[1] + e2 * delta[0]];
        }
    }

    let mut a = Mat::<f64>::zeros(2, 2);
    let (c0, c1) = (cst[0], cst[1]);
    if lt {
        let x11 = [c0 * e1 + c1 * e2, -c0 * e2 + c1 * e1];
        let x21 = [snt * e1, -snt * e2];
        let x12 = [
            sgn * (c0 * gamma[0] + c1 * gamma[1]) - snt * e1,
            sgn * (-c0 * gamma[1] + c1 * gamma[0]) - snt * e2,
        ];
        let x22 = [c0 * e1 + c1 * e2 + sgn * snt * gamma[0], c0 * e2 - c1 * e1 - sgn * snt * gamma[1]];
        s[(0, 0)] = c0 * x11[0] + c1 * x11[1] - snt * x12[0];
        let tr = c0 * x21[0] + c1 * x21[1] - snt * x22[0];
        let ti = c0 * x21[1] - c1 * x21[0] - snt * x22[1];
        s[(1, 0)] = dt[0] * tr - dt[1] * ti;
        let tr = c0 * x12[0] - c1 * x12[1] + snt * x11[0];
        let ti = c0 * x12[1] + c1 * x12[0] + snt * x11[1];
        s[(0, 1)] = dt[0] * tr + dt[1] * ti;
        s[(1, 1)] = c0 * x22[0] - c1 * x22[1] + snt * x21[0];

        let tr = dp[0] * eta;
        let ti = -dp[1] * eta;
        let x11 = [csp[0] * tr - csp[1] * ti + snp * delta[0], csp[0] * ti + csp[1] * tr - snp * delta[1]];
        let x21 = snp * alpha;
        let x12 = [
            -snp * tr + csp[0] * delta[0] - csp[1] * delta[1],
            -snp * ti - csp[0] * delta[1] - csp[1] * delta[0],
        ];
        let x22 = [csp[0] * alpha, -csp[1] * alpha];
        let tr = c0 * x11[0] - c1 * x11[1] - snt * x21;
        let ti = c0 * x22[1] + c1 * x22[0];
        a[(0, 0)] = dt[0] * tr + dt[1] * ti;
        let tr = c0 * x12[0] - c1 * x12[1] - snt * x22[0];
        let ti = c0 * x12[1] + c1 * x12[0] - snt * x22[0];
        a[(0, 1)] = dt[0] * tr + dt[1] * ti;
        a[(1, 1)] = c0 * x22[0] + c1 * x22[1] + snt * x12[0];
    } else {
        let x11 = [c0 * e1 + c1 * e2, c0 * e2 - c1 * e1];
        let x21 = [-snt * e1, -snt * e2];
        let x12 = [
            sgn * (c0 * gamma[0] - c1 * gamma[1]) + snt * e1,
            sgn * (-c0 * gamma[1] - c1 * gamma[0]) - snt * e2,
        ];
        let x22 = [c0 * e1 + c1 * e2 - sgn * snt * gamma[0], -c0 * e2 + c1 * e1 + sgn * snt * gamma[1]];
        s[(0, 0)] = c0 * x11[0] - c1 * x11[1] + snt * x12[0];
        let tr = c0 * x21[0] - c1 * x21[1] + snt * x22[0];
        let ti = c0 * x21[1] + c1 * x21[0] + snt * x22[1];
        s[(1, 0)] = dt[0] * tr - dt[1] * ti;
        let tr = c0 * x12[0] + c1 * x12[1] - snt * x11[0];
        let ti = c0 * x12[1] - c1 * x12[0] - snt * x11[1];
        s[(0, 1)] = dt[0] * tr + dt[1] * ti;
        s[(1, 1)] = c0 * x22[0] + c1 * x22[1] - snt * x21[0];

        let tr = dp[0] * eta;
        let ti = -dp[1] * eta;
        let x11 = [csp[0] * alpha, csp[1] * alpha];
        let x21 = snp * alpha;
        let x12 = [
            csp[0] * delta[0] + csp[1] * delta[1] - snp * tr,
            -csp[0] * delta[1] + csp[1] * delta[0] - snp * ti,
        ];
        let x22 = [csp[0] * tr + csp[1] * ti + snp * delta[0], csp[0] * ti - csp[1] * tr - snp * delta[1]];
        a[(0, 0)] = c0 * x11[0] - c1 * x11[1] + snt * x12[0];
        a[(0, 1)] = c0 * x12[0] + c1 * x12[1] - snt * x11[0];
        let tr = c0 * x22[0] + c1 * x22[1] - snt * x21;
        let ti = c0 * x22[1] - c1 * x22[0];
        a[(1, 1)] = dt[0] * tr + dt[1] * ti;
    }
    if scale != 1.0 {
        a[(0, 0)] *= scale;
        a[(0, 1)] *= scale;
        a[(1, 1)] *= scale;
    }
    Ok(Sb03oy { a, scale, perturbed: info1 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn check(discr: bool, tr: Trans, isgn: i32, s0: Mat<f64>) {
        let r0 = mat![[1.0, 0.5], [7.0, -2.0]];
        let mut s = s0.clone();
        let mut r = r0.clone();
        let o = sb03oy(discr, tr, isgn, s.as_mut(), r.as_mut()).unwrap();
        let u = mat![[r[(0, 0)], r[(0, 1)]], [0.0, r[(1, 1)]]];
        let rt = mat![[r0[(0, 0)], r0[(0, 1)]], [0.0, r0[(1, 1)]]];
        let lt = tr == Trans::Yes;
        let op = |m: &Mat<f64>| if lt { m.transpose().to_owned() } else { m.clone() };
        let (ou, os, or) = (op(&u), op(&s0), op(&rt));
        let x: Mat<f64> = ou.transpose() * &ou;
        let rhs: Mat<f64> = or.transpose() * &or * (-(isgn as f64) * o.scale * o.scale);
        let lhs: Mat<f64> = if discr { os.transpose() * &x * &os - &x } else { os.transpose() * &x + &x * &os };
        assert!((&lhs - &rhs).norm_max() < 1e-12, "lyap {discr} {lt} {isgn}");
        assert!(u[(0, 0)] >= 0.0 && u[(1, 1)] >= 0.0);
        let (l1, r1): (Mat<f64>, Mat<f64>) = if lt { (&u * &s, &s0 * &u) } else { (&s * &u, &u * &s0) };
        assert!((&l1 - &r1).norm_max() < 1e-12, "B {discr} {lt} {isgn}");
        let l2: Mat<f64> = if lt { &u * &o.a } else { &o.a * &u };
        let r2: Mat<f64> = &rt * (o.scale * o.scale);
        assert!((&l2 - &r2).norm_max() < 1e-12, "A {discr} {lt} {isgn}");
        assert_eq!(o.a[(1, 0)], 0.0);
        assert!(o.scale == 1.0 && !o.perturbed);
    }

    #[test]
    fn all_modes() {
        let sc = mat![[-1.0, 2.0], [-3.0, -0.5]];
        let sd = mat![[0.3, 0.6], [-0.5, 0.2]];
        let sdiv = mat![[1.5, 3.0], [-2.0, 1.0]];
        for tr in [Trans::No, Trans::Yes] {
            check(false, tr, 1, sc.clone());
            check(false, tr, -1, &sc * -1.0);
            check(true, tr, 1, sd.clone());
            check(true, tr, -1, sdiv.clone());
        }
    }

    #[test]
    fn errors() {
        let mut r = mat![[1.0, 0.0], [0.0, 1.0]];
        let mut s = mat![[-1.0, 0.0], [0.0, -2.0]];
        let e = sb03oy(false, Trans::No, 1, s.as_mut(), r.as_mut());
        assert!(matches!(e, Err(Error::Computation { info: 4, .. })));
        let mut s = mat![[1.0, 2.0], [-3.0, 0.5]];
        let e = sb03oy(false, Trans::No, 1, s.as_mut(), r.as_mut());
        assert!(matches!(e, Err(Error::Computation { info: 2, .. })));
        let e = sb03oy(false, Trans::No, 0, s.as_mut(), r.as_mut());
        assert!(matches!(e, Err(Error::IllegalArgument("ISGN"))));
    }
}
