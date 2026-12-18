//! DLARFG: generate an elementary (Householder) reflector, reference LAPACK semantics.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// DLARFG: find `H = I - tau [1; v][1; v]'` with `H [alpha; x] = [beta; 0]`.
/// On exit `alpha` holds `beta`, `x` holds `v`, and `tau` is returned
/// (`tau = 0` means `H = I`).
///
/// Purpose: SLICOT relies on the exact LAPACK reflector (sign of beta, scaling of v).
/// Reference: plans/20261218_173616_complete-slicot-port.md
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
            if !(beta.abs() < safmin && knt < 20) {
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
    fn annihilates() {
        let mut alpha = 3.0;
        let mut x = col![4.0];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-15);
        // H [3; 4] = [3; 4] - tau (3 + 4 v) [1; v]
        let v = x[0];
        let s = tau * (3.0 + 4.0 * v);
        assert!((3.0 - s - alpha).abs() < 1e-14);
        assert!((4.0 - s * v).abs() < 1e-14);
    }

    #[test]
    fn zero_x_and_tiny() {
        let mut alpha = 2.0;
        let mut x = col![0.0, 0.0];
        assert_eq!(dlarfg(&mut alpha, x.as_mut()), 0.0);
        assert_eq!(alpha, 2.0);
        let mut alpha = 1e-300;
        let mut x = col![1e-300];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha / (-2f64.sqrt() * 1e-300) - 1.0).abs() < 1e-14);
        assert!((tau - (1.0 + 1.0 / 2f64.sqrt())).abs() < 1e-14);
    }
}
