//! DLARFG: generate an elementary reflector (reference LAPACK form).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use crate::la::dnrm2::dnrm2;
use faer::ColMut;

/// DLARFG: find `H = I - tau * [1; v] * [1; v]^T` with `H * [alpha; x] = [beta; 0]`.
/// On exit `alpha` holds `beta`, `x` holds `v`; returns `tau` (0 when `H = I`).
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    if x.nrows() == 0 {
        return 0.0;
    }
    let mut xnorm = dnrm2(x.as_ref());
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
            for i in 0..x.nrows() {
                x[i] *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = dnrm2(x.as_ref());
        beta = -alpha.hypot(xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let s = 1.0 / (*alpha - beta);
    for i in 0..x.nrows() {
        x[i] *= s;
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
        assert!((alpha + 5.0).abs() < 1e-15);
        // H * [3; 4] first entry: 3 - tau * (3 + v*4) = beta
        let v = x[0];
        let w = 3.0 + v * 4.0;
        assert!((3.0 - tau * w - alpha).abs() < 1e-14);
        assert!((4.0 - tau * w * v).abs() < 1e-14);
        let mut a0 = 2.0;
        assert_eq!(dlarfg(&mut a0, col![0.0].as_mut()), 0.0);
    }
}
