//! DE01PD: convolution or deconvolution of two real signals by Hartley transform (SSS-DE01PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::de01od::Conv;
use crate::d::dg01::{dg01od, Scramble, Weights};
use crate::error::{Error, Result};
use crate::la::dladiv::dladiv;

/// DE01PD: on exit `a` holds the convolution or deconvolution of `a` and `b`.
/// N = `a.len()` must be a power of 2 or 0, and `b.len() == N`; `b` is overwritten.
/// `w` is the long weight vector of DG01OD (length >= N - log2(N), not
/// referenced when N <= 1); `wght` becomes `Available` on exit when N > 1.
///
/// Purpose: Port of SLICOT DE01PD.
/// Rationale: Uses three scrambled DG01OD Hartley transforms with the Fortran's pairing loop.
/// Reference: Req: SSS-DE01PD, plans/20261218_173616_complete-slicot-port.md
pub fn de01pd(conv: Conv, wght: &mut Weights, a: &mut [f64], b: &mut [f64], w: &mut [f64]) -> Result<()> {
    let n = a.len();
    if (n >= 1 && !n.is_power_of_two()) || b.len() != n {
        return Err(Error::IllegalArgument("N"));
    }
    let lconv = conv == Conv::Convolution;
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        a[0] = if lconv { a[0] * b[0] } else { a[0] / b[0] };
        return Ok(());
    }
    let m = n.trailing_zeros() as usize;
    dg01od(Scramble::Output, wght, a, w)?;
    dg01od(Scramble::Output, wght, b, w)?;
    let mut len = 1usize;
    if lconv {
        a[0] = 2.0 * a[0] * b[0];
        a[1] = 2.0 * a[1] * b[1];
    } else {
        a[0] = 0.5 * a[0] / b[0];
        a[1] = 0.5 * a[1] / b[1];
    }
    for _ in 1..m {
        len *= 2;
        let mut r1 = 2 * len;
        for p1 in len + 1..=len + len / 2 {
            let (p, r) = (p1 - 1, r1 - 1);
            if lconv {
                let t1 = b[p] + b[r];
                let t2 = b[p] - b[r];
                let t3 = t2 * a[p];
                a[p] = t1 * a[p] + t2 * a[r];
                a[r] = t1 * a[r] - t3;
            } else {
                let (t1, t2) = dladiv(a[p], a[r], b[p] + b[r], b[r] - b[p]);
                a[p] = t1;
                a[r] = t2;
            }
            r1 -= 1;
        }
    }
    dg01od(Scramble::Input, wght, a, w)?;
    let s = if lconv { 0.5 / n as f64 } else { 2.0 / n as f64 };
    a.iter_mut().for_each(|x| *x *= s);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_circular_convolution_and_inverts() {
        let a0 = [1.0, 2.0, -1.0, 0.5, 0.3, -2.0, 1.5, 0.7];
        let b0 = [3.0, 0.0, 1.0, 1.0, -0.5, 0.2, 0.1, 0.4];
        let n = 8;
        let c: Vec<f64> = (0..n).map(|k| (0..n).map(|i| a0[i] * b0[(k + n - i) % n]).sum()).collect();
        let mut w = [0.0; 5];
        let mut wg = Weights::NotAvailable;
        let (mut a, mut b) = (a0, b0);
        de01pd(Conv::Convolution, &mut wg, &mut a, &mut b, &mut w).unwrap();
        assert_eq!(wg, Weights::Available);
        for i in 0..n {
            assert!((a[i] - c[i]).abs() < 1e-12);
        }
        let mut b = b0;
        de01pd(Conv::Deconvolution, &mut wg, &mut a, &mut b, &mut w).unwrap();
        for i in 0..n {
            assert!((a[i] - a0[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn small_and_bad_n() {
        let mut wg = Weights::NotAvailable;
        let (mut a, mut b) = ([6.0], [3.0]);
        de01pd(Conv::Deconvolution, &mut wg, &mut a, &mut b, &mut []).unwrap();
        assert_eq!(a[0], 2.0);
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        assert!(de01pd(Conv::Convolution, &mut wg, &mut a, &mut b, &mut []).is_err());
    }
}
