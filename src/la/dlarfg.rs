//! DLARFG: generate an elementary reflector (reference LAPACK semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// DLARFG: find `H = I - tau [1; v][1; v]^T` with `H [alpha; x] = [beta; 0]`.
/// On return `alpha` holds `beta`, `x` holds `v`; the result is `tau`
/// (`tau = 0` and `H = I` when `x` is zero).
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let m = x.nrows();
    if m == 0 {
        return 0.0;
    }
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
            for i in 0..m {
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
    for i in 0..m {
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
        let (a0, x0) = (3.0, col![4.0, 0.0]);
        let mut a = a0;
        let mut x = x0.clone();
        let tau = dlarfg(&mut a, x.as_mut());
        assert!((a + 5.0).abs() < 1e-14);
        // H [a0; x0] first entry = a0 - tau (a0 + v.x0) must equal beta.
        let w = a0 + x[0] * x0[0] + x[1] * x0[1];
        assert!((a0 - tau * w - a).abs() < 1e-14);
        assert!((x0[0] - tau * w * x[0]).abs() < 1e-14);
        let mut z = col![0.0];
        assert_eq!(dlarfg(&mut 2.0, z.as_mut()), 0.0);
    }
}
