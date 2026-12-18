//! DLASV2: SVD of a 2x2 upper triangular matrix (reference LAPACK semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// Result of [`dlasv2`]: signed singular values and the left/right rotations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svd2 {
    pub ssmin: f64,
    pub ssmax: f64,
    pub snr: f64,
    pub csr: f64,
    pub snl: f64,
    pub csl: f64,
}

/// DLASV2: for `[[f, g], [0, h]]` compute
/// `[[csl, snl], [-snl, csl]] * A * [[csr, -snr], [snr, csr]] = diag(ssmax, ssmin)`
/// with `|ssmax| >= |ssmin|`.
/// Rationale: SB01BY depends on the exact signs of the rotations and values.
pub fn dlasv2(f: f64, g: f64, h: f64) -> Svd2 {
    let sign = |a: f64, b: f64| a.abs().copysign(b);
    let eps = f64::EPSILON * 0.5;
    let (mut ft, mut fa, mut ht, mut ha) = (f, f.abs(), h, h.abs());
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let (mut ssmin, mut ssmax, mut clt, mut crt, mut slt, mut srt);
    if ga == 0.0 {
        ssmin = ha;
        ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        let mut gasmal = true;
        ssmin = 0.0;
        ssmax = 0.0;
        clt = 0.0;
        crt = 0.0;
        slt = 0.0;
        srt = 0.0;
        if ga > fa {
            pmax = 2;
            if fa / ga < eps {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > 1.0 { fa / (ga / ha) } else { (fa / ga) * ha };
                clt = 1.0;
                slt = ht / gt;
                srt = 1.0;
                crt = ft / gt;
            }
        }
        if gasmal {
            let d = fa - ha;
            let mut l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == 0.0 { m.abs() } else { (l * l + mm).sqrt() };
            let a = 0.5 * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == 0.0 {
                t = if l == 0.0 { sign(2.0, ft) * sign(1.0, gt) } else { gt / sign(d, ft) + m / t };
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            l = (t * t + 4.0).sqrt();
            crt = 2.0 / l;
            srt = t / l;
            clt = (crt + srt * m) / a;
            slt = (ht / ft) * srt / a;
        }
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let tsign = match pmax {
        1 => sign(1.0, csr) * sign(1.0, csl) * sign(1.0, f),
        2 => sign(1.0, snr) * sign(1.0, csl) * sign(1.0, g),
        _ => sign(1.0, snr) * sign(1.0, snl) * sign(1.0, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(1.0, f) * sign(1.0, h));
    Svd2 { ssmin, ssmax, snr, csr, snl, csl }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn diagonalizes() {
        for &(f, g, h) in &[(3.0, 1.0, 2.0), (1.0, 5.0, -2.0), (-0.5, 0.0, 4.0), (2.0, 1e-20, 1.0), (1e-18, 3.0, 2.0)] {
            let r = dlasv2(f, g, h);
            let a = mat![[f, g], [0.0, h]];
            let ul = mat![[r.csl, r.snl], [-r.snl, r.csl]];
            let vr = mat![[r.csr, -r.snr], [r.snr, r.csr]];
            let d: Mat<f64> = &ul * &a * &vr;
            let s = r.ssmax.abs();
            assert!((d[(0, 0)] - r.ssmax).abs() <= 1e-14 * s);
            assert!((d[(1, 1)] - r.ssmin).abs() <= 1e-14 * s);
            assert!(d[(0, 1)].abs() <= 1e-14 * s && d[(1, 0)].abs() <= 1e-14 * s);
            assert!(r.ssmax.abs() >= r.ssmin.abs());
        }
    }
}
