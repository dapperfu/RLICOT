//! DLARFG: generate an elementary reflector (reference LAPACK semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// Purpose: Householder vector in the exact LAPACK form SLICOT relies on.
/// Rationale: Port of reference DLARFG including the underflow rescaling.
/// Reference: plans/20261218_173616_complete-slicot-port.md
///
/// Given `alpha` and `x`, finds `H = I - tau [1; v][1, v^T]` with
/// `H [alpha; x] = [beta; 0]`. On return `alpha` holds `beta`, `x` holds
/// `v`, and `tau` is returned.
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let mut xnorm = x.as_ref().norm_l2();
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = SAFE_MIN / EPS;
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            for i in 0..x.nrows() {
                x[i] *= rsafmn;
            }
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
    fn reflects() {
        let mut alpha = 3.0;
        let mut x = col![4.0, 0.0];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-14);
        let vx = 3.0 + x[0] * 4.0;
        assert!((3.0 - tau * vx - alpha).abs() < 1e-14);
        assert!((4.0 - tau * vx * x[0]).abs() < 1e-14);
        let mut a = 2.0;
        let mut z = col![0.0];
        assert_eq!(dlarfg(&mut a, z.as_mut()), 0.0);
    }
}
