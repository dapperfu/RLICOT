//! DLANV2: Schur factorization of a real 2x2 nonsymmetric matrix in
//! standardized form (reference LAPACK 3.x semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// Result of [`dlanv2`]: the standardized `[[a, b], [c, d]]`, eigenvalues
/// `(rt1r + i*rt1i, rt2r + i*rt2i)` and rotation `(cs, sn)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Schur2 {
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

/// DLANV2: `[[a,b],[c,d]] = [[cs,-sn],[sn,cs]] * [[aa,bb],[cc,dd]] * [[cs,sn],[-sn,cs]]`
/// with either `cc == 0` (real eigenvalues) or `aa == dd` and `bb*cc < 0`.
/// Rationale: the standardized form and eigenvalue order are part of the
/// output SLICOT relies on, so the reference algorithm is ported.
pub fn dlanv2(mut a: f64, mut b: f64, mut c: f64, mut d: f64) -> Schur2 {
    let sign = |x: f64, y: f64| x.abs().copysign(y);
    let eps = f64::EPSILON;
    let safmn2 = 2f64.powi(-485);
    let safmx2 = 1.0 / safmn2;
    let (mut cs, mut sn);
    if c == 0.0 {
        cs = 1.0;
        sn = 0.0;
    } else if b == 0.0 {
        cs = 0.0;
        sn = 1.0;
        std::mem::swap(&mut a, &mut d);
        b = -c;
        c = 0.0;
    } else if a - d == 0.0 && sign(1.0, b) != sign(1.0, c) {
        cs = 1.0;
        sn = 0.0;
    } else {
        let mut temp = a - d;
        let mut p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * sign(1.0, b) * sign(1.0, c);
        let mut scale = p.abs().max(bcmax);
        let mut z = (p / scale) * p + (bcmax / scale) * bcmis;
        if z >= 4.0 * eps {
            z = p + sign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d -= (bcmax / z) * bcmis;
            let tau = c.hypot(z);
            cs = z / tau;
            sn = c / tau;
            b -= c;
            c = 0.0;
        } else {
            let mut count = 0;
            let mut sigma = b + c;
            loop {
                count += 1;
                scale = temp.abs().max(sigma.abs());
                if scale >= safmx2 {
                    sigma *= safmn2;
                    temp *= safmn2;
                    if count <= 20 {
                        continue;
                    }
                }
                if scale <= safmn2 {
                    sigma *= safmx2;
                    temp *= safmx2;
                    if count <= 20 {
                        continue;
                    }
                }
                break;
            }
            p = 0.5 * temp;
            let mut tau = sigma.hypot(temp);
            cs = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(1.0, sigma);
            let aa = a * cs + b * sn;
            let bb = -a * sn + b * cs;
            let cc = c * cs + d * sn;
            let dd = -c * sn + d * cs;
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            temp = 0.5 * (a + d);
            a = temp;
            d = temp;
            if c != 0.0 {
                if b != 0.0 {
                    if sign(1.0, b) == sign(1.0, c) {
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        p = sign(sab * sac, c);
                        tau = 1.0 / (b + c).abs().sqrt();
                        a = temp + p;
                        d = temp - p;
                        b -= c;
                        c = 0.0;
                        let cs1 = sab * tau;
                        let sn1 = sac * tau;
                        let t = cs * cs1 - sn * sn1;
                        sn = cs * sn1 + sn * cs1;
                        cs = t;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                    let t = cs;
                    cs = -sn;
                    sn = t;
                }
            }
        }
    }
    let (rt1i, rt2i) = if c == 0.0 {
        (0.0, 0.0)
    } else {
        let t = b.abs().sqrt() * c.abs().sqrt();
        (t, -t)
    };
    Schur2 { a, b, c, d, rt1r: a, rt1i, rt2r: d, rt2i, cs, sn }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn standardizes() {
        for &(a, b, c, d) in &[(1.0, 2.0, 3.0, 4.0), (1.0, -2.0, 3.0, 1.5), (0.0, 1.0, -1.0, 0.0), (2.0, 0.0, 1.0, 3.0), (1.0, 1e-9, -1e-9, 1.0)] {
            let r = dlanv2(a, b, c, d);
            let q = mat![[r.cs, -r.sn], [r.sn, r.cs]];
            let t = mat![[r.a, r.b], [r.c, r.d]];
            let back: Mat<f64> = &q * &t * q.transpose();
            let orig = mat![[a, b], [c, d]];
            for i in 0..2 {
                for j in 0..2 {
                    assert!((back[(i, j)] - orig[(i, j)]).abs() < 1e-13);
                }
            }
            assert!(r.c == 0.0 || (r.a == r.d && r.b * r.c < 0.0));
            assert!((r.rt1r + r.rt2r - (a + d)).abs() < 1e-13);
        }
    }
}
