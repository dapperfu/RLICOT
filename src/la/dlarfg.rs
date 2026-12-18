//! DLARFG: generate an elementary reflector (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// DLARFG: find `H = I - tau * v * v^T`, `v = [1; x_out]`, with
/// `H * [alpha; x] = [beta; 0]`. On return `alpha` holds `beta`, `x` holds
/// `v(2:n)`, and `tau` is returned (`0` when `x = 0`, so `H = I`).
/// Purpose: Householder vectors in the exact LAPACK form, which SLICOT stores.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let mut xnorm = x.as_ref().norm_l2();
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = SAFE_MIN / EPS;
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            x *= faer::Scale(rsafmn);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = x.as_ref().norm_l2();
        beta = -alpha.hypot(xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    x *= faer::Scale(1.0 / (*alpha - beta));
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
        let mut x = col![4.0, 0.0];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-15);
        // H * [3; 4; 0] = [3 - tau*w, 4 - tau*w*v2, ...] with w = v^T [3;4;0]
        let w = 3.0 + x[0] * 4.0;
        assert!((3.0 - tau * w - alpha).abs() < 1e-14);
        assert!((4.0 - tau * w * x[0]).abs() < 1e-14);
        let mut a = 2.0;
        let mut z = col![0.0];
        assert_eq!(dlarfg(&mut a, z.as_mut()), 0.0);
        assert_eq!(a, 2.0);
    }
}
