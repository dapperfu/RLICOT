//! DLARFG: generate an elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// Purpose: DLARFG: find `H = I - tau [1; v] [1; v]'` with `H [alpha; x] = [beta; 0]`.
/// On return `alpha` holds beta and `x` holds v; returns tau (0 when x = 0).
/// Rationale: Ported from LAPACK, including the rescaling loop for tiny beta,
/// because callers store v and tau as the factored form.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let nrm = |x: &ColMut<'_, f64>| (0..x.nrows()).fold(0.0f64, |s, i| s.hypot(x[i]));
    let mut xnorm = nrm(&x);
    if x.nrows() == 0 || xnorm == 0.0 {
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
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = nrm(&x);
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
    fn annihilates_x() {
        let mut alpha = 3.0;
        let mut x = col![4.0, 0.0];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-15);
        assert!((tau - 1.6).abs() < 1e-15);
        assert!((x[0] - 0.5).abs() < 1e-15);
        let mut a = 2.0;
        let mut z = col![0.0];
        assert_eq!(dlarfg(&mut a, z.as_mut()), 0.0);
        assert_eq!(a, 2.0);
    }
}
