//! SB08ND: spectral factorization of a discrete-time polynomial (SSS-SB08ND).
//! Reference: Req: SSS-SB08ND, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::s::sb08::sb08md::Acona;
use crate::s::sb08::sb08ny::sb08ny;

/// Result of [`sb08nd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Sb08ndResult {
    /// Coefficients of the spectral factor `E(z)`, increasing powers of `z`.
    pub e: Vec<f64>,
    /// Estimate of the accuracy of the coefficients of `E`.
    pub res: f64,
}

/// SB08ND: compute a real polynomial `E(z)` with zeros outside the unit
/// circle such that `E(1/z)*E(z) = B(z) = A(1/z)*A(z)`. `a` holds `DA+1`
/// coefficients of `A(z)` (`Acona::A`) or of `B(z)` (`Acona::B`) in
/// increasing powers of `z`; on exit `a` holds those of `B(z)`.
///
/// Errors: INFO = 2 `B` is not of the form `A(1/z)*A(z)` (or `a[0] <= 0`
/// with `Acona::B`); 3 no convergence in 30 iterations; 4 a non-Schur
/// iterate.
/// Reference: Req: SSS-SB08ND, plans/20261218_173616_complete-slicot-port.md
pub fn sb08nd(acona: Acona, a: &mut [f64]) -> Result<Sb08ndResult> {
    if a.is_empty() {
        return Err(Error::IllegalArgument("DA"));
    }
    let nc = a.len();
    let da = nc - 1;
    let mut e: Vec<f64> = match acona {
        Acona::B => {
            if a[0] <= 0.0 {
                return Err(Error::Computation { info: 2, reason: "B(z) is not A(1/z)*A(z)" });
            }
            a.to_vec()
        }
        Acona::A => sb08ny(a).0,
    };
    // 1-based work array laid out as the Fortran DWORK.
    let lalpha = 1;
    let lro = lalpha + nc;
    let leta = lro + nc;
    let lambda = leta + nc;
    let lq = lambda + nc;
    let mut w = vec![0.0; 5 * nc + 1];
    let a0 = e[0];
    let sa0 = a0.sqrt();
    let mut s = 0.0;
    for j in 0..nc {
        a[j] = e[j];
        e[j] /= sa0;
        w[lq + j] = e[j];
        s += e[j] * e[j];
    }
    let mut res0 = s - a0;
    let mut res = 0.0;
    let mut it = 0;
    let mut conv = false;
    let mut hurwtz = true;
    while it < 30 && !conv && hurwtz {
        it += 1;
        for j in 0..nc {
            w[leta + j] = 2.0 * a[j];
            w[lalpha + j] = w[lq + j];
        }
        let mut k = 1;
        while k <= da && hurwtz {
            let nck = nc - k;
            for t in 0..=nck {
                w[lro + t] = w[lalpha + nck - t];
            }
            let r = w[lalpha + nck] / w[lro + nck];
            if r.abs() >= 1.0 {
                hurwtz = false;
            } else {
                w[lambda + k - 1] = r;
                for t in 0..nck {
                    w[lalpha + t] -= r * w[lro + t];
                }
                let r = w[leta + nck] / w[lalpha];
                w[leta + nck] = r;
                for i in 1..nck {
                    w[leta + i] -= r * w[lalpha + nck - i];
                }
                k += 1;
            }
        }
        if !hurwtz {
            break;
        }
        for j in 0..nc {
            e[j] = w[lq + j];
        }
        let (b, tolq) = sb08ny(&e);
        res = 0.0f64;
        for j in 0..nc {
            w[lq + j] = b[j] - a[j];
            res = res.max(w[lq + j].abs());
        }
        conv = res < tolq || res0 < 0.0;
        if !conv {
            w[leta] = 0.5 * w[leta] / w[lalpha];
            for k in (1..=da).rev() {
                let nck = nc - k + 1;
                for t in 0..nck {
                    w[lro + t] = w[leta + nck - 1 - t];
                }
                let r = w[lambda + k - 1];
                for t in 0..nck {
                    w[leta + t] -= r * w[lro + t];
                }
            }
            let mut s = 0.0;
            for j in 0..nc {
                let v = 0.5 * (w[leta + j] + e[j]);
                w[lq + j] = v;
                s += v * v;
            }
            res0 = s - a0;
            conv = w[lq] > e[0];
        }
    }
    // The Fortran DSWAP pair leaves E in reversed order.
    e.reverse();
    if !conv {
        return Err(if hurwtz {
            Error::Computation { info: 3, reason: "no convergence in 30 iterations" }
        } else if it == 1 {
            Error::Computation { info: 2, reason: "B(z) is not A(1/z)*A(z)" }
        } else {
            Error::Computation { info: 4, reason: "last iterate is not a Schur polynomial" }
        });
    }
    Ok(Sb08ndResult { e, res })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example() {
        let mut a = vec![2.0, 4.5, 1.0];
        let r = sb08nd(Acona::A, &mut a).unwrap();
        let eb = [25.25, 13.5, 2.0];
        let ee = [0.5, 3.0, 4.0];
        for i in 0..3 {
            assert!((a[i] - eb[i]).abs() < 1e-9);
            assert!((r.e[i] - ee[i]).abs() < 1e-9);
        }
    }

    #[test]
    fn errors() {
        assert!(matches!(sb08nd(Acona::B, &mut [0.0, 1.0]), Err(Error::Computation { info: 2, .. })));
        assert_eq!(sb08nd(Acona::A, &mut []), Err(Error::IllegalArgument("DA")));
        let r = sb08nd(Acona::A, &mut [-3.0]).unwrap();
        assert!((r.e[0].abs() - 3.0).abs() < 1e-15);
    }
}
