//! DLARFG: generate an elementary reflector, in the reference LAPACK form
//! `H = I - tau * [1; v] * [1; v]'`. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlamch::{dlamch, Mach};
use faer::ColMut;

/// DLARFG: with `n - 1 = x.nrows()`, find `H` such that `H * [alpha; x] = [beta; 0]`.
/// Overwrites `alpha` with `beta` and `x` with `v`; returns `tau` (0 when `x`
/// is zero, so `H = I`). `beta` has the opposite sign of the input `alpha`.
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let nrm = |x: &ColMut<'_, f64>| x.as_ref().norm_l2();
    let mut xnorm = nrm(&x);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = dlamch(Mach::SafeMin) / dlamch(Mach::Eps);
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        // xnorm and beta may be inaccurate: scale x and recompute them.
        while beta.abs() < safmin && knt < 20 {
            knt += 1;
            for i in 0..x.nrows() {
                x[i] *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
        }
        xnorm = nrm(&x);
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
        for scale in [1.0, 1e-300] {
            let a0 = 3.0 * scale;
            let x0 = col![4.0 * scale, 0.0];
            let mut alpha = a0;
            let mut x = x0.clone();
            let tau = dlarfg(&mut alpha, x.as_mut());
            assert!((alpha + 5.0 * scale).abs() <= 1e-15 * scale);
            // Apply H to [a0; x0]: w = [1 v]' * [a0; x0].
            let w = a0 + x[0] * x0[0] + x[1] * x0[1];
            assert!((a0 - tau * w - alpha).abs() <= 1e-14 * scale);
            assert!((x0[0] - tau * w * x[0]).abs() <= 1e-14 * scale);
        }
        let mut alpha = 2.0;
        let mut x = col![0.0];
        assert_eq!(dlarfg(&mut alpha, x.as_mut()), 0.0);
        assert_eq!(alpha, 2.0);
    }
}
