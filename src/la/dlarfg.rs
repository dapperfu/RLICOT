//! LAPACK DLARFG: generate an elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DLARFG: find `H = I - tau * [1; v] [1; v]^T` with `H [alpha; x] = [beta; 0]`.
/// On return `alpha` holds `beta`, `x` holds `v`, and `tau` is returned
/// (`tau = 0` when `x` is zero, so `H = I`). Same scaling as reference LAPACK.
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    if x.nrows() == 0 {
        return 0.0;
    }
    let mut xnorm = x.as_ref().norm_l2();
    if xnorm == 0.0 {
        return 0.0;
    }
    let safmin = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);
    let rsafmn = 1.0 / safmin;
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            for i in 0..x.nrows() {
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
    for i in 0..x.nrows() {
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
    fn annihilates() {
        let mut alpha = 3.0;
        let mut x = col![4.0];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-14);
        // H [3;4] = [3;4] - tau*v*(v^T [3;4]) with v = [1; x0]
        let w = 3.0 + x[0] * 4.0;
        assert!((3.0 - tau * w - alpha).abs() < 1e-14);
        assert!((4.0 - tau * x[0] * w).abs() < 1e-14);
        let mut a = 2.0;
        assert_eq!(dlarfg(&mut a, col![0.0].as_mut()), 0.0);
        assert_eq!(a, 2.0);
    }
}
