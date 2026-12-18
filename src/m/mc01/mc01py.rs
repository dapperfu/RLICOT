//! MC01PY: real polynomial from its zeros, decreasing powers.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MC01PY: coefficients, in decreasing powers of `x`, of the real
/// polynomial `P(x) = (x - r(1)) * ... * (x - r(K))` (SSS-MC01PY).
///
/// Complex zeros must appear as consecutive conjugate pairs. Fails with
/// INFO = K when the last zero is complex, or INFO = i+1 when zero `i+1`
/// is not the conjugate of the complex zero `i` (1-based).
///
/// Reference: Req: SSS-MC01PY, plans/20261218_173616_complete-slicot-port.md
pub fn mc01py(rez: &[f64], imz: &[f64]) -> Result<Vec<f64>> {
    let k = rez.len();
    if imz.len() != k {
        return Err(Error::IllegalArgument("IMZ"));
    }
    let mut p = vec![0.0; k + 1];
    p[0] = 1.0;
    // w[j] holds p[j+1] of the polynomial built so far.
    let mut w = vec![0.0; k];
    let mut i = 1;
    while i <= k {
        let (u, v) = (rez[i - 1], imz[i - 1]);
        w[i - 1] = 0.0;
        if v == 0.0 {
            for t in 0..i {
                w[t] -= u * p[t];
            }
        } else {
            if i == k {
                return Err(Error::Computation { info: k as i32, reason: "last zero is complex" });
            } else if u != rez[i] || v != -imz[i] {
                return Err(Error::Computation {
                    info: (i + 1) as i32,
                    reason: "complex zero not followed by its conjugate",
                });
            }
            w[i] = 0.0;
            for t in 0..i {
                w[t] -= (u + u) * p[t];
            }
            let s = u * u + v * v;
            for t in 0..i {
                w[t + 1] += s * p[t];
            }
            i += 1;
        }
        p[1..=i].copy_from_slice(&w[..i]);
        i += 1;
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic() {
        // (x - 2)(x - j)(x + j) = x^3 - 2x^2 + x - 2
        assert_eq!(
            mc01py(&[2.0, 0.0, 0.0], &[0.0, 1.0, -1.0]).unwrap(),
            vec![1.0, -2.0, 1.0, -2.0]
        );
        // complex pair first: (x^2 - 2x + 2)(x - 3) = x^3 - 5x^2 + 8x - 6
        assert_eq!(
            mc01py(&[1.0, 1.0, 3.0], &[1.0, -1.0, 0.0]).unwrap(),
            vec![1.0, -5.0, 8.0, -6.0]
        );
        assert_eq!(mc01py(&[], &[]).unwrap(), vec![1.0]);
    }

    #[test]
    fn errors() {
        assert!(matches!(mc01py(&[0.0], &[1.0]), Err(Error::Computation { info: 1, .. })));
        assert!(matches!(
            mc01py(&[1.0, 2.0], &[1.0, -1.0]),
            Err(Error::Computation { info: 2, .. })
        ));
    }
}
