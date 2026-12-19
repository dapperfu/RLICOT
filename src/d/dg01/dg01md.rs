//! DG01MD: discrete Fourier transform of a complex signal (SSS-DG01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// Direction of a Fourier transform (Fortran INDI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FourierDir {
    /// 'D': direct transform, kernel exp(-2*pi*j/N).
    Direct,
    /// 'I': inverse transform, kernel exp(2*pi*j/N), not scaled by 1/N.
    Inverse,
}

/// DG01MD: in-place radix-2 FFT of the complex signal `xr + j*xi`.
/// N = `xr.len()` must be a power of 2 with N >= 2, and `xi.len() == N`.
///
/// Purpose: Port of SLICOT DG01MD.
/// Rationale: Decimation-in-time butterflies kept as in the Fortran so rounding matches.
/// Reference: Req: SSS-DG01MD, plans/20261218_173616_complete-slicot-port.md
pub fn dg01md(indi: FourierDir, xr: &mut [f64], xi: &mut [f64]) -> Result<()> {
    let n = xr.len();
    if n < 2 || !n.is_power_of_two() || xi.len() != n {
        return Err(Error::IllegalArgument("N"));
    }
    // Bit-reversal shuffle.
    let mut j = 1usize;
    for i in 1..=n {
        if j > i {
            xr.swap(i - 1, j - 1);
            xi.swap(i - 1, j - 1);
        }
        let mut k = n / 2;
        while j > k {
            j -= k;
            k /= 2;
            if k < 2 {
                break;
            }
        }
        j += k;
    }
    // Decimation in time.
    let mut pi2 = 8.0 * 1.0f64.atan();
    if indi == FourierDir::Direct {
        pi2 = -pi2;
    }
    /*
     * Purpose: Let the butterfly loop vectorize.
     * Rationale: Twiddles come from the Fortran recurrence and are stored first, so the butterflies run over contiguous elements.
     * Assumptions: Each butterfly does the same operations in the same order without FMA, so results are bit-identical to the Fortran loop order.
     * Reference: Req: SSS-DG01MD, plans/20261218_173616_complete-slicot-port.md
     */
    let mut twr = vec![0.0f64; n / 2];
    let mut twi = vec![0.0f64; n / 2];
    let mut i = 1usize;
    while i < n {
        let l = 2 * i;
        let whelp = pi2 / l as f64;
        let wstpi = whelp.sin();
        let h = (0.5 * whelp).sin();
        let wstpr = -2.0 * h * h;
        let (mut wr, mut wi) = (1.0f64, 0.0f64);
        for q in 0..i {
            twr[q] = wr;
            twi[q] = wi;
            let w = wr;
            wr = wr + wr * wstpr - wi * wstpi;
            wi = wi + w * wstpi + wi * wstpr;
        }
        let (twr, twi) = (&twr[..i], &twi[..i]);
        for (br, bi) in xr.chunks_exact_mut(l).zip(xi.chunks_exact_mut(l)) {
            let (lr, hr) = br.split_at_mut(i);
            let (li, hi) = bi.split_at_mut(i);
            for q in 0..i {
                let tr = twr[q] * hr[q] - twi[q] * hi[q];
                let ti = twr[q] * hi[q] + twi[q] * hr[q];
                hr[q] = lr[q] - tr;
                hi[q] = li[q] - ti;
                lr[q] += tr;
                li[q] += ti;
            }
        }
        i = l;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive_dft_and_roundtrips() {
        let n = 8;
        let xr0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let xi0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).cos()).collect();
        let (mut xr, mut xi) = (xr0.clone(), xi0.clone());
        dg01md(FourierDir::Direct, &mut xr, &mut xi).unwrap();
        for k in 0..n {
            let (mut sr, mut si) = (0.0, 0.0);
            for i in 0..n {
                let t = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
                sr += xr0[i] * t.cos() - xi0[i] * t.sin();
                si += xr0[i] * t.sin() + xi0[i] * t.cos();
            }
            assert!((xr[k] - sr).abs() < 1e-12 && (xi[k] - si).abs() < 1e-12);
        }
        dg01md(FourierDir::Inverse, &mut xr, &mut xi).unwrap();
        for i in 0..n {
            assert!((xr[i] / n as f64 - xr0[i]).abs() < 1e-12);
            assert!((xi[i] / n as f64 - xi0[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_bad_n() {
        let mut a = [0.0; 6];
        let mut b = [0.0; 6];
        assert_eq!(dg01md(FourierDir::Direct, &mut a, &mut b), Err(Error::IllegalArgument("N")));
        assert!(dg01md(FourierDir::Direct, &mut a[..1], &mut b[..1]).is_err());
    }
}
