//! DLANV2: Schur factorization of a real 2-by-2 nonsymmetric matrix in
//! standardized form, ported from reference LAPACK 3.x (output form matters).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// Result of [`dlanv2`]: the standardized block `[a b; c d]`, the eigenvalues
/// `(rt1r, rt1i)`, `(rt2r, rt2i)` and the rotation `(cs, sn)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dlanv2 {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub rt1r: f64,
    pub rt1i: f64,
    pub rt2r: f64,
    pub rt2i: f64,
    pub cs: f64,
    pub sn: f64,
}

/// Purpose: standard 2-by-2 Schur blocks for SLICOT eigenvalue routines.
/// Reference: plans/20261218_173616_complete-slicot-port.md
///
/// DLANV2: compute `[a b; c d] = [cs -sn; sn cs] [aa bb; cc dd] [cs sn; -sn cs]`
/// where either `cc = 0` (real eigenvalues) or `aa = dd` and `bb*cc < 0`.
pub fn dlanv2(mut a: f64, mut b: f64, mut c: f64, mut d: f64) -> Dlanv2 {
    const MULTPL: f64 = 4.0;
    let eps = f64::EPSILON; // DLAMCH('P')
    let safmin = f64::MIN_POSITIVE;
    let safmn2 = 2f64.powi((((safmin / eps).ln() / 2f64.ln()) / 2.0) as i32);
    let safmx2 = 1.0 / safmn2;
    let (mut cs, mut sn);
    if c == 0.0 {
        cs = 1.0;
        sn = 0.0;
    } else if b == 0.0 {
        cs = 0.0;
        sn = 1.0;
        let temp = d;
        d = a;
        a = temp;
        b = -c;
        c = 0.0;
    } else if (a - d) == 0.0 && b.signum() != c.signum() {
        cs = 1.0;
        sn = 0.0;
    } else {
        let temp = a - d;
        let mut p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * sign(1.0, b) * sign(1.0, c);
        let mut scale = p.abs().max(bcmax);
        let mut z = (p / scale) * p + (bcmax / scale) * bcmis;
        if z >= MULTPL * eps {
            // Real eigenvalues.
            z = p + sign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d -= (bcmax / z) * bcmis;
            let tau = dlapy2(c, z);
            cs = z / tau;
            sn = c / tau;
            b -= c;
            c = 0.0;
        } else {
            // Complex or nearly equal real eigenvalues: make diagonal equal.
            // Faithful rescaling loop of LAPACK 3.10+.
            let mut t = temp;
            let mut sigma = b + c;
            let mut count = 0;
            loop {
                count += 1;
                scale = t.abs().max(sigma.abs());
                if scale >= safmx2 {
                    sigma *= safmn2;
                    t *= safmn2;
                    if count <= 20 {
                        continue;
                    }
                }
                if scale <= safmn2 {
                    sigma *= safmx2;
                    t *= safmx2;
                    if count <= 20 {
                        continue;
                    }
                }
                break;
            }
            p = 0.5 * t;
            let tau = dlapy2(sigma, t);
            cs = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(1.0, sigma);
            // [aa bb; cc dd] = [a b; c d] [cs -sn; sn cs]
            let aa = a * cs + b * sn;
            let bb = -a * sn + b * cs;
            let cc = c * cs + d * sn;
            let dd = -c * sn + d * cs;
            // [a b; c d] = [cs sn; -sn cs] [aa bb; cc dd]
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            let temp = 0.5 * (a + d);
            a = temp;
            d = temp;
            if c != 0.0 {
                if b != 0.0 {
                    if b.signum() == c.signum() {
                        // Real eigenvalues: reduce to upper triangular.
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        p = sign(sab * sac, c);
                        let tau = 1.0 / (b + c).abs().sqrt();
                        a = temp + p;
                        d = temp - p;
                        b -= c;
                        c = 0.0;
                        let cs1 = sab * tau;
                        let sn1 = sac * tau;
                        let t2 = cs * cs1 - sn * sn1;
                        sn = cs * sn1 + sn * cs1;
                        cs = t2;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                    let t2 = cs;
                    cs = -sn;
                    sn = t2;
                }
            }
        }
    }
    let rt1r = a;
    let rt2r = d;
    let (rt1i, rt2i) = if c == 0.0 {
        (0.0, 0.0)
    } else {
        let v = b.abs().sqrt() * c.abs().sqrt();
        (v, -v)
    };
    Dlanv2 { a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn }
}

fn sign(a: f64, b: f64) -> f64 {
    if b >= 0.0 {
        a.abs()
    } else {
        -a.abs()
    }
}

fn dlapy2(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(a: f64, b: f64, c: f64, d: f64) -> Dlanv2 {
        let r = dlanv2(a, b, c, d);
        // Q^T [a b; c d] Q == standardized, Q = [cs -sn; sn cs]... verify
        // [a b;c d] = Q S Q^T with Q = [cs -sn; sn cs].
        let (cs, sn) = (r.cs, r.sn);
        let q = [[cs, -sn], [sn, cs]];
        let s = [[r.a, r.b], [r.c, r.d]];
        let mut qs = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                qs[i][j] = q[i][0] * s[0][j] + q[i][1] * s[1][j];
            }
        }
        let mut m = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                m[i][j] = qs[i][0] * q[j][0] + qs[i][1] * q[j][1];
            }
        }
        let orig = [[a, b], [c, d]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((m[i][j] - orig[i][j]).abs() < 1e-13, "{r:?}");
            }
        }
        assert!(r.c == 0.0 || (r.a == r.d && r.b * r.c < 0.0));
        r
    }

    #[test]
    fn real_and_complex() {
        let r = check(4.0, 1.0, 2.0, 3.0);
        assert_eq!(r.c, 0.0);
        let mut ev = [r.rt1r, r.rt2r];
        ev.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((ev[0] - 2.0).abs() < 1e-14 && (ev[1] - 5.0).abs() < 1e-14);
        let r = check(1.0, -2.0, 3.0, 1.5);
        assert!(r.rt1i > 0.0 && r.rt2i == -r.rt1i);
        assert!((r.rt1r - 1.25).abs() < 1e-14);
        assert!((r.rt1i * r.rt1i - (6.0 - 0.0625)).abs() < 1e-12);
        check(1.0, 0.0, 3.0, 2.0);
        check(1.0, 2.0, 0.0, 2.0);
        check(2.0, 1.0, 1.0, 2.0);
    }
}
