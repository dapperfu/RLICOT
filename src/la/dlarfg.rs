//! DLARFG: generate an elementary (Householder) reflector, reference LAPACK form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// DLARFG: find `H = I - tau * v * v'` with `v = [1; x_out]` such that
/// `H * [alpha; x] = [beta; 0]`. `alpha` is overwritten by `beta`, `x` by
/// `v(2:n)`; returns `tau` (0 when `H = I`).
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let mut xnorm = x.as_ref().norm_l2();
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
    fn annihilates_tail() {
        let mut a = 3.0;
        let mut x = col![4.0, 0.0];
        let tau = dlarfg(&mut a, x.as_mut());
        assert!((a + 5.0).abs() < 1e-15);
        assert!((tau - 1.6).abs() < 1e-15);
        assert!((x[0] - 0.5).abs() < 1e-15);
        // H * [3; 4; 0] with v = [1; x]: first entry equals beta.
        let v = [1.0, x[0], x[1]];
        let y = [3.0, 4.0, 0.0];
        let d: f64 = v.iter().zip(y).map(|(a, b)| a * b).sum();
        for k in 1..3 {
            assert!((y[k] - tau * v[k] * d).abs() < 1e-14);
        }
        let mut z = col![0.0];
        let mut b = 2.0;
        assert_eq!(dlarfg(&mut b, z.as_mut()), 0.0);
        assert_eq!(b, 2.0);
    }
}
