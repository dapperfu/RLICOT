//! DK01MD: anti-aliasing window applied to a real signal (SSS-DK01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// Window type (Fortran TYPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Window {
    /// 'M': Hamming window.
    Hamming,
    /// 'N': Hann window.
    Hann,
    /// 'Q': quadratic window.
    Quadratic,
}

/// DK01MD: multiplies `a` (N = `a.len()` >= 1) in place by the chosen window.
/// As in the Fortran, N = 1 divides by N-1 = 0 and yields NaN.
///
/// Purpose: Port of SLICOT DK01MD.
/// Reference: Req: SSS-DK01MD, plans/20261218_173616_complete-slicot-port.md
pub fn dk01md(typ: Window, a: &mut [f64]) -> Result<()> {
    let n = a.len();
    if n == 0 {
        return Err(Error::IllegalArgument("N"));
    }
    let fn_ = (n - 1) as f64;
    let temp = 4.0 * 1.0f64.atan() / fn_;
    match typ {
        Window::Hamming => {
            for (i, v) in a.iter_mut().enumerate() {
                *v *= 0.54 + 0.46 * (temp * i as f64).cos();
            }
        }
        Window::Hann => {
            for (i, v) in a.iter_mut().enumerate() {
                *v *= 0.5 * (1.0 + (temp * i as f64).cos());
            }
        }
        Window::Quadratic => {
            let n1 = (n - 1) / 2 + 1;
            for (i, v) in a.iter_mut().enumerate() {
                let buf = i as f64 / fn_;
                let t = buf * buf;
                if i + 1 <= n1 {
                    *v *= (1.0 - 2.0 * t) * (1.0 - buf);
                } else {
                    *v *= 2.0 * (1.0 - buf * t);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_values() {
        let mut a = [1.0; 5];
        dk01md(Window::Hann, &mut a).unwrap();
        let e = [1.0, 0.5 * (1.0 + 0.5f64.sqrt()), 0.5, 0.5 * (1.0 - 0.5f64.sqrt()), 0.0];
        for i in 0..5 {
            assert!((a[i] - e[i]).abs() < 1e-15);
        }
        let mut a = [1.0; 5];
        dk01md(Window::Quadratic, &mut a).unwrap();
        let e = [1.0, (1.0 - 0.125) * 0.75, 0.5 * 0.5, 2.0 * (1.0 - 0.421875), 0.0];
        for i in 0..5 {
            assert!((a[i] - e[i]).abs() < 1e-15, "{i}");
        }
        let mut a = [2.0, 2.0];
        dk01md(Window::Hamming, &mut a).unwrap();
        assert!((a[0] - 2.0).abs() < 1e-15 && (a[1] - 0.16).abs() < 1e-15);
    }

    #[test]
    fn rejects_empty() {
        assert_eq!(dk01md(Window::Hann, &mut []), Err(Error::IllegalArgument("N")));
    }
}
