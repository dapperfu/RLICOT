//! LAPACK DLARFG: generate an elementary Householder reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DLARFG: find `H = I - tau [1; v] [1; v]^T` with `H [alpha; x] = [beta; 0]`.
/// On return `alpha` holds `beta`, `x` holds `v`; returns `tau`
/// (0 when `x` is already zero, so `H = I`).
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let n = x.nrows();
    if n == 0 {
        return 0.0;
    }
    let mut xnorm = x.as_ref().norm_l2();
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = f64::MIN_POSITIVE / f64::EPSILON;
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            for i in 0..n {
                x[i] *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = x.as_ref().norm_l2();
        beta = -alpha.hypot(xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let scal = 1.0 / (*alpha - beta);
    for i in 0..n {
        x[i] *= scal;
    }
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn reflects_onto_first_axis() {
        let (a0, x0) = (3.0, col![4.0, 0.0]);
        let mut alpha = a0;
        let mut x = x0.clone();
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-14);
        // H [a0; x0] = [a0; x0] - tau * w * [1; v], w = a0 + v.x0
        let w = a0 + x[0] * x0[0] + x[1] * x0[1];
        assert!((a0 - tau * w - alpha).abs() < 1e-14);
        assert!((x0[0] - tau * w * x[0]).abs() < 1e-14);
        let mut z = col![0.0];
        let mut b = 2.0;
        assert_eq!(dlarfg(&mut b, z.as_mut()), 0.0);
    }
}
