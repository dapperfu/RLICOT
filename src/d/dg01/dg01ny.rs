//! DG01NY: real-signal post/pre-processing step of a half-length FFT (SSS-DG01NY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dg01md::FourierDir;
use crate::error::{Error, Result};

/// DG01NY: with N = `xr.len() - 1`, combines (Direct) the N-point complex FFT of
/// a 2N-point real signal into its first N+1 Fourier coefficients, or (Inverse)
/// performs the reverse splitting. Both slices have length N+1; for Inverse the
/// entry N+1 must hold the coefficient N+1. N >= 1.
///
/// Purpose: Port of SLICOT DG01NY, the helper of DG01ND.
/// Rationale: The twiddle recursion is kept as in the Fortran so rounding matches.
/// Assumptions: The Fortran performs no argument checks; lengths are checked here only to avoid panics.
/// Reference: Req: SSS-DG01NY, plans/20261218_173616_complete-slicot-port.md
pub fn dg01ny(indi: FourierDir, xr: &mut [f64], xi: &mut [f64]) -> Result<()> {
    if xr.len() < 2 || xi.len() != xr.len() {
        return Err(Error::IllegalArgument("N"));
    }
    let n = xr.len() - 1;
    let lindi = indi == FourierDir::Direct;
    let mut pi2 = 8.0 * 1.0f64.atan();
    if lindi {
        pi2 = -pi2;
    }
    let whelp = pi2 / (2 * n) as f64;
    let wstpi = whelp.sin();
    let h = (0.5 * whelp).sin();
    let wstpr = -2.0 * h * h;
    let mut wi = 0.0f64;
    let mut wr;
    if lindi {
        wr = 1.0f64;
        xr[n] = xr[0];
        xi[n] = xi[0];
    } else {
        wr = -1.0f64;
    }
    for i in 1..=n / 2 + 1 {
        let j = n + 2 - i;
        let (i0, j0) = (i - 1, j - 1);
        let mut ar = xr[i0] + xr[j0];
        let mut ai = xi[i0] - xi[j0];
        let mut br = xi[i0] + xi[j0];
        let mut bi = xr[j0] - xr[i0];
        if lindi {
            ar *= 0.5;
            ai *= 0.5;
            br *= 0.5;
            bi *= 0.5;
        }
        let helpr = wr * br - wi * bi;
        let helpi = wr * bi + wi * br;
        xr[i0] = ar + helpr;
        xi[i0] = ai + helpi;
        xr[j0] = ar - helpr;
        xi[j0] = helpi - ai;
        let w = wr;
        wr = wr + wr * wstpr - wi * wstpi;
        wi = wi + wi * wstpr + w * wstpi;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::dg01md::dg01md;
    use super::*;

    #[test]
    fn real_fft_via_half_length() {
        // 2N-point real signal packed as N complex samples.
        let n = 4;
        let x: Vec<f64> = (0..2 * n).map(|i| (i as f64 * 0.9).sin() + 0.1 * i as f64).collect();
        let mut xr: Vec<f64> = (0..n).map(|i| x[2 * i]).collect();
        let mut xi: Vec<f64> = (0..n).map(|i| x[2 * i + 1]).collect();
        dg01md(FourierDir::Direct, &mut xr, &mut xi).unwrap();
        xr.push(0.0);
        xi.push(0.0);
        dg01ny(FourierDir::Direct, &mut xr, &mut xi).unwrap();
        for k in 0..=n {
            let (mut sr, mut si) = (0.0, 0.0);
            for (i, v) in x.iter().enumerate() {
                let t = -2.0 * std::f64::consts::PI * (k * i) as f64 / (2 * n) as f64;
                sr += v * t.cos();
                si += v * t.sin();
            }
            assert!((xr[k] - sr).abs() < 1e-12, "re {k}");
            assert!((xi[k] - si).abs() < 1e-12, "im {k}");
        }
    }

    #[test]
    fn rejects_bad_lengths() {
        let mut a = [0.0; 3];
        let mut b = [0.0; 2];
        assert!(dg01ny(FourierDir::Direct, &mut a, &mut b).is_err());
    }
}
