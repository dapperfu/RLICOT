//! DLARFG: generate a real elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// DLARFG: for the vector `(alpha, x)` of order `n = 1 + x.nrows()`, find
/// `H = I - tau*(1,v)*(1,v)'` with `H*(alpha,x) = (beta,0)`. On return `alpha`
/// holds `beta`, `x` holds `v`, and `tau` is returned (`0` when `H = I`).
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    if x.nrows() == 0 {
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
    fn reflects_onto_e1() {
        let (a0, x0) = (3.0, col![4.0, 0.0, 12.0]);
        let mut a = a0;
        let mut x = x0.clone();
        let tau = dlarfg(&mut a, x.as_mut());
        assert!((a + 13.0).abs() < 1e-14);
        // H*(a0,x0) = (a0,x0) - tau*v*(v'*(a0,x0)), v = (1,x)
        let vtx = a0 + (0..3).map(|i| x[i] * x0[i]).sum::<f64>();
        assert!((a0 - tau * vtx - a).abs() < 1e-13);
        for i in 0..3 {
            assert!((x0[i] - tau * x[i] * vtx).abs() < 1e-13);
        }
        let mut b = 2.0;
        assert_eq!(dlarfg(&mut b, col![0.0].as_mut()), 0.0);
    }
}
