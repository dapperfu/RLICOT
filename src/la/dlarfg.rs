//! DLARFG: generate an elementary reflector, ported from reference LAPACK
//! (the stored vector/tau form is used by callers).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DLARFG: find `H = I - tau [1; v][1 v^T]` with `H [alpha; x] = [beta; 0]`.
/// On exit `alpha` holds beta and `x` holds v. Returns tau (0 when H = I).
/// The reflector order is `x.nrows() + 1`.
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let n1 = x.nrows();
    if n1 == 0 {
        return 0.0;
    }
    let mut xnorm = x.as_ref().norm_l2();
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            for i in 0..n1 {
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
    for i in 0..n1 {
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
        let (a0, x0) = (3.0, [4.0, 0.0]);
        let mut alpha = a0;
        let mut x = col![x0[0], x0[1]];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5.0).abs() < 1e-14);
        // Apply H to [a0; x0]: first component beta, rest zero.
        let v = [1.0, x[0], x[1]];
        let y = [a0, x0[0], x0[1]];
        let d: f64 = (0..3).map(|i| v[i] * y[i]).sum();
        for i in 0..3 {
            let r = y[i] - tau * d * v[i];
            assert!((r - if i == 0 { alpha } else { 0.0 }).abs() < 1e-14);
        }
        let mut z = col![0.0, 0.0];
        let mut b = 2.0;
        assert_eq!(dlarfg(&mut b, z.as_mut()), 0.0);
        assert_eq!(b, 2.0);
    }
}
