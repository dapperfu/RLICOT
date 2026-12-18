//! DE01OD: convolution or deconvolution of two real signals by FFT (SSS-DE01OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::d::dg01::{dg01md, FourierDir};
use crate::error::{Error, Result};
use crate::la::dladiv::dladiv;

/// Operation performed on two signals (Fortran CONV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conv {
    /// 'C': convolution.
    Convolution,
    /// 'D': deconvolution.
    Deconvolution,
}

/// DE01OD: on exit `a` holds the convolution or deconvolution of `a` and `b`.
/// N = `a.len()` must be a power of 2 with N >= 2, and `b.len() == N`.
/// `b` is overwritten.
///
/// Purpose: Port of SLICOT DE01OD.
/// Rationale: Pairs the DG01MD transform terms exactly as the Fortran does.
/// Reference: Req: SSS-DE01OD, plans/20261218_173616_complete-slicot-port.md
pub fn de01od(conv: Conv, a: &mut [f64], b: &mut [f64]) -> Result<()> {
    let n = a.len();
    if n < 2 || !n.is_power_of_two() || b.len() != n {
        return Err(Error::IllegalArgument("N"));
    }
    let lconv = conv == Conv::Convolution;
    dg01md(FourierDir::Direct, a, b)?;
    let ast = if lconv {
        a[0] * b[0]
    } else if b[0] == 0.0 {
        0.0
    } else {
        a[0] / b[0]
    };
    let nd2p1 = n / 2 + 1;
    let mut j = nd2p1;
    for kj in nd2p1..=n {
        let (jj, k) = (j - 1, kj - 1);
        let ac = 0.5 * (a[jj] + a[k]);
        let as_ = 0.5 * (b[jj] - b[k]);
        let bc = 0.5 * (b[k] + b[jj]);
        let bs = 0.5 * (a[k] - a[jj]);
        let (cr, ci) = if lconv {
            (ac * bc - as_ * bs, as_ * bc + ac * bs)
        } else if bc.abs().max(bs.abs()) == 0.0 {
            (0.0, 0.0)
        } else {
            dladiv(ac, as_, bc, bs)
        };
        a[jj] = cr;
        b[jj] = ci;
        a[k] = cr;
        b[k] = -ci;
        j -= 1;
    }
    a[0] = ast;
    b[0] = 0.0;
    dg01md(FourierDir::Inverse, a, b)?;
    let s = 1.0 / n as f64;
    a.iter_mut().for_each(|x| *x *= s);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circ(a: &[f64], b: &[f64]) -> Vec<f64> {
        let n = a.len();
        (0..n).map(|k| (0..n).map(|i| a[i] * b[(k + n - i) % n]).sum()).collect()
    }

    #[test]
    fn convolution_is_circular_and_deconvolution_inverts_it() {
        let a0 = [1.0, 2.0, -1.0, 0.5];
        let b0 = [3.0, 0.0, 1.0, 1.0];
        let (mut a, mut b) = (a0, b0);
        de01od(Conv::Convolution, &mut a, &mut b).unwrap();
        let c = circ(&a0, &b0);
        for i in 0..4 {
            assert!((a[i] - c[i]).abs() < 1e-13);
        }
        let (mut d, mut b) = (a, b0);
        de01od(Conv::Deconvolution, &mut d, &mut b).unwrap();
        for i in 0..4 {
            assert!((d[i] - a0[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn rejects_bad_n() {
        let (mut a, mut b) = ([0.0; 6], [0.0; 6]);
        assert_eq!(de01od(Conv::Convolution, &mut a, &mut b), Err(Error::IllegalArgument("N")));
        assert!(de01od(Conv::Convolution, &mut a[..1], &mut b[..1]).is_err());
    }
}
