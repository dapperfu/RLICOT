//! DG01ND: discrete Fourier transform of a real signal (SSS-DG01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::dg01md::{dg01md, FourierDir};
use super::dg01ny::dg01ny;
use crate::error::{Error, Result};

/// DG01ND: with N = `xr.len() - 1` (a power of 2, N >= 2), computes the
/// direct transform of the 2N-sample real signal whose odd samples are
/// `xr[..N]` and even samples `xi[..N]`, returning the first N+1 Fourier
/// coefficients in `xr`/`xi`; or (Inverse) the reverse: from N+1 coefficients
/// it returns the odd/even parts of the signal in `xr[..N]`/`xi[..N]`.
///
/// Purpose: Port of SLICOT DG01ND.
/// Rationale: Composes DG01MD and DG01NY in the Fortran order.
/// Reference: Req: SSS-DG01ND, plans/20261218_173616_complete-slicot-port.md
pub fn dg01nd(indi: FourierDir, xr: &mut [f64], xi: &mut [f64]) -> Result<()> {
    if xr.len() < 3 || !(xr.len() - 1).is_power_of_two() || xi.len() != xr.len() {
        return Err(Error::IllegalArgument("N"));
    }
    let n = xr.len() - 1;
    if indi == FourierDir::Inverse {
        dg01ny(indi, xr, xi)?;
    }
    dg01md(indi, &mut xr[..n], &mut xi[..n])?;
    if indi == FourierDir::Direct {
        dg01ny(indi, xr, xi)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive_dft_and_roundtrips() {
        let a = [1.0, -2.0, 0.5, 3.0, 4.0, -1.0, 2.5, 0.25];
        let n = 4;
        let mut xr: Vec<f64> = (0..=n).map(|i| if i < n { a[2 * i] } else { 0.0 }).collect();
        let mut xi: Vec<f64> = (0..=n).map(|i| if i < n { a[2 * i + 1] } else { 0.0 }).collect();
        dg01nd(FourierDir::Direct, &mut xr, &mut xi).unwrap();
        for m in 0..=n {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &ai) in a.iter().enumerate() {
                let t = -std::f64::consts::PI * (m * i) as f64 / n as f64;
                re += ai * t.cos();
                im += ai * t.sin();
            }
            assert!((xr[m] - re).abs() < 1e-12 && (xi[m] - im).abs() < 1e-12, "{m}");
        }
        dg01nd(FourierDir::Inverse, &mut xr, &mut xi).unwrap();
        for i in 0..n {
            assert!((xr[i] - 2.0 * n as f64 * a[2 * i]).abs() < 1e-12);
            assert!((xi[i] - 2.0 * n as f64 * a[2 * i + 1]).abs() < 1e-12);
        }
    }

    #[test]
    fn bad_n() {
        let mut x = vec![0.0; 4];
        let mut y = vec![0.0; 4];
        assert!(dg01nd(FourierDir::Direct, &mut x, &mut y).is_err());
    }
}
