//! MC01OD: complex polynomial from its zeros.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MC01OD: coefficients of the complex polynomial
/// `P(x) = (x - r(1)) * ... * (x - r(K))` with `r(i) = rez[i] + j*imz[i]`
/// (SSS-MC01OD).
///
/// Returns `(rep, imp)`, the real and imaginary parts of the `K+1`
/// coefficients in increasing powers of `x`.
///
/// Reference: Req: SSS-MC01OD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01od(rez: &[f64], imz: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let k = rez.len();
    if imz.len() != k {
        return Err(Error::IllegalArgument("IMZ"));
    }
    let mut rep = vec![0.0; k + 1];
    let mut imp = vec![0.0; k + 1];
    rep[0] = 1.0;
    let mut wr = vec![0.0; k + 1];
    let mut wi = vec![0.0; k + 1];
    for i in 1..=k {
        let (u, v) = (rez[i - 1], imz[i - 1]);
        // Multiply the degree i-1 polynomial by (x - u - j*v).
        wr[0] = 0.0;
        wi[0] = 0.0;
        wr[1..=i].copy_from_slice(&rep[..i]);
        wi[1..=i].copy_from_slice(&imp[..i]);
        if u != 0.0 {
            for t in 0..i {
                wr[t] -= u * rep[t];
                wi[t] -= u * imp[t];
            }
        }
        if v != 0.0 {
            for t in 0..i {
                wr[t] += v * imp[t];
                wi[t] -= v * rep[t];
            }
        }
        rep[..=i].copy_from_slice(&wr[..=i]);
        imp[..=i].copy_from_slice(&wi[..=i]);
    }
    Ok((rep, imp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single() {
        assert_eq!(mc01od(&[], &[]).unwrap(), (vec![1.0], vec![0.0]));
        assert_eq!(
            mc01od(&[2.0], &[3.0]).unwrap(),
            (vec![-2.0, 1.0], vec![-3.0, 0.0])
        );
        assert!(mc01od(&[1.0], &[]).is_err());
    }

    #[test]
    fn conjugate_pair_is_real() {
        // (x - j)(x + j) = x^2 + 1
        let (re, im) = mc01od(&[0.0, 0.0], &[1.0, -1.0]).unwrap();
        assert_eq!(re, vec![1.0, 0.0, 1.0]);
        assert!(im.iter().all(|x| *x == 0.0));
    }
}
