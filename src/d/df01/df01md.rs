//! DF01MD: sine or cosine transform of a real signal (SSS-DF01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::d::dg01::{dg01nd, FourierDir};
use crate::error::{Error, Result};

/// Which transform DF01MD computes (Fortran SICO = 'S' or 'C').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinCos {
    Sine,
    Cosine,
}

/// DF01MD: overwrite the N-sample signal `a` (N = 2^k + 1, N >= 5) sampled
/// with step `dt` by its sine or cosine transform.
///
/// Purpose: Port of SLICOT DF01MD.
/// Rationale: Builds the complex signal and calls DG01ND as the Fortran does.
/// Reference: Req: SSS-DF01MD, plans/20261218_173616_complete-slicot-port.md
pub fn df01md(sico: SinCos, dt: f64, a: &mut [f64]) -> Result<()> {
    let n = a.len();
    if n < 5 || !(n - 1).is_power_of_two() {
        return Err(Error::IllegalArgument("N"));
    }
    let m = n - 1;
    let md2 = (n + 1) / 2;
    let pibym = std::f64::consts::PI / m as f64;
    let sine = sico == SinCos::Sine;
    /*
     * Purpose: Hold DWORK as one buffer, xr then xi, as the Fortran does.
     * Rationale: The output loops then index it directly, with no per-element branch between xr and xi, so they run faster with the same arithmetic.
     * Reference: Req: SSS-DF01MD, plans/20261218_173616_complete-slicot-port.md
     */
    let mut dwork = vec![0.0; 2 * md2];
    let (xr, xi) = dwork.split_at_mut(md2);
    let mut a0 = 0.0;
    // Fortran A(k) is a[k-1].
    let mut i2 = 0;
    if sine {
        xr[0] = -2.0 * a[1];
        xr[md2 - 1] = 2.0 * a[m - 1];
        for i in (4..=m).step_by(2) {
            i2 += 1;
            xr[i2] = a[i - 3] - a[i - 1];
            xi[i2] = -a[i - 2];
        }
    } else {
        xr[0] = 2.0 * a[0];
        xr[md2 - 1] = 2.0 * a[n - 1];
        a0 = a[1];
        for i in (4..=m).step_by(2) {
            i2 += 1;
            xr[i2] = 2.0 * a[i - 2];
            xi[i2] = 2.0 * (a[i - 3] - a[i - 1]);
            a0 += a[i - 1];
        }
        a0 *= 2.0;
    }
    dg01nd(FourierDir::Inverse, xr, xi)?;
    // Fortran DWORK(k) is w[k-1].
    let w = &dwork;
    if sine {
        a[0] = 0.0;
        a[n - 1] = 0.0;
    } else {
        a[0] = 2.0 * dt * (w[0] + a0);
        a[n - 1] = 2.0 * dt * (w[0] - a0);
    }
    let sg = if sine { -1.0 } else { 1.0 };
    // Odd i reads DWORK(MD2+1+i/2) and DWORK(N-i/2); even i reads DWORK(i/2+1) and DWORK(MD2-i/2).
    for i in 1..m {
        let (k1, k2) = if i % 2 == 1 { (md2 + i / 2, n - 1 - i / 2) } else { (i / 2, md2 - 1 - i / 2) };
        let w1 = w[k1];
        let w2 = sg * w[k2];
        let w3 = 2.0 * (pibym * i as f64).sin();
        a[i] = dt * (w1 + w2 - (w1 - w2) / w3);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_n() {
        assert!(df01md(SinCos::Sine, 1.0, &mut [0.0; 6]).is_err());
        assert!(df01md(SinCos::Sine, 1.0, &mut [0.0; 3]).is_err());
    }

    #[test]
    fn sine_endpoints_zero() {
        let mut a = [0.3, 1.0, -2.0, 0.5, 4.0];
        df01md(SinCos::Sine, 0.5, &mut a).unwrap();
        assert_eq!(a[0], 0.0);
        assert_eq!(a[4], 0.0);
    }

    #[test]
    fn cosine_is_linear() {
        let x = [0.3, 1.0, -2.0, 0.5, 4.0, 1.5, -0.7, 2.2, 0.1];
        let mut a = x;
        let mut b = x.map(|v| 3.0 * v);
        df01md(SinCos::Cosine, 1.0, &mut a).unwrap();
        df01md(SinCos::Cosine, 1.0, &mut b).unwrap();
        for k in 0..9 {
            assert!((3.0 * a[k] - b[k]).abs() < 1e-12);
        }
    }
}
