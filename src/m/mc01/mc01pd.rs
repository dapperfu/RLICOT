//! MC01PD: real polynomial from its zeros, increasing powers.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MC01PD: coefficients, in increasing powers of `x`, of the real
/// polynomial `P(x) = (x - r(1)) * ... * (x - r(K))` (SSS-MC01PD).
///
/// Complex zeros must appear as consecutive conjugate pairs. Fails with
/// INFO = K when the last zero is complex, or INFO = i+1 when zero `i+1`
/// is not the conjugate of the complex zero `i` (1-based).
///
/// Reference: Req: SSS-MC01PD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01pd(rez: &[f64], imz: &[f64]) -> Result<Vec<f64>> {
    let k = rez.len();
    if imz.len() != k {
        return Err(Error::IllegalArgument("IMZ"));
    }
    let mut p = vec![0.0; k + 1];
    p[0] = 1.0;
    let mut w = vec![0.0; k + 1];
    let mut i = 1;
    while i <= k {
        let (u, v) = (rez[i - 1], imz[i - 1]);
        w[0] = 0.0;
        if v == 0.0 {
            w[1..=i].copy_from_slice(&p[..i]);
            for t in 0..i {
                w[t] -= u * p[t];
            }
            i += 1;
        } else {
            if i == k {
                return Err(Error::Computation { info: k as i32, reason: "last zero is complex" });
            } else if u != rez[i] || v != -imz[i] {
                return Err(Error::Computation {
                    info: (i + 1) as i32,
                    reason: "complex zero not followed by its conjugate",
                });
            }
            w[1] = 0.0;
            w[2..i + 2].copy_from_slice(&p[..i]);
            for t in 0..i {
                w[t + 1] -= (u + u) * p[t];
            }
            let s = u * u + v * v;
            for t in 0..i {
                w[t] += s * p[t];
            }
            i += 2;
        }
        p[..i].copy_from_slice(&w[..i]);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic() {
        // (x - 1)(x - j)(x + j) = x^3 - x^2 + x - 1
        assert_eq!(
            mc01pd(&[1.0, 0.0, 0.0], &[0.0, 1.0, -1.0]).unwrap(),
            vec![-1.0, 1.0, -1.0, 1.0]
        );
        assert_eq!(mc01pd(&[], &[]).unwrap(), vec![1.0]);
    }

    #[test]
    fn errors() {
        assert_eq!(
            mc01pd(&[1.0], &[1.0]),
            Err(Error::Computation { info: 1, reason: "last zero is complex" })
        );
        assert!(matches!(
            mc01pd(&[1.0, 1.0], &[1.0, 1.0]),
            Err(Error::Computation { info: 2, .. })
        ));
    }
}
