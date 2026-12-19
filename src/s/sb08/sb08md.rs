//! SB08MD: spectral factorization of a continuous-time polynomial (SSS-SB08MD).
//! Reference: Req: SSS-SB08MD, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::s::sb08::sb08my::sb08my;

/// Which polynomial the caller supplies (Fortran ACONA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Acona {
    /// The coefficients of `A` are supplied ('A').
    A,
    /// The coefficients of `B` are supplied ('B').
    B,
}

/// Result of [`sb08md`].
#[derive(Debug, Clone, PartialEq)]
pub struct Sb08mdResult {
    /// Coefficients of the stable spectral factor `E(s)`, increasing powers of `s`.
    pub e: Vec<f64>,
    /// Estimate of the accuracy of the coefficients of `E`.
    pub res: f64,
}

/// SB08MD: compute a real polynomial `E(s)` with zeros in the open left
/// half plane such that `E(-s)*E(s) = B(s) = A(-s)*A(s)`. `a` holds `DA+1`
/// coefficients: of `A(s)` in increasing powers of `s` (`Acona::A`) or of
/// `B(s)` in increasing powers of `s^2` (`Acona::B`). On exit `a` holds the
/// coefficients of `B(s)` in increasing powers of `s^2`.
///
/// Errors: INFO = 1 all coefficients zero; 2 `B` is not of the form
/// `A(-s)*A(s)`; 3 no convergence in 30 iterations; 4 unstable iterate.
/// Reference: Req: SSS-SB08MD, plans/20261218_173616_complete-slicot-port.md
pub fn sb08md(acona: Acona, a: &mut [f64]) -> Result<Sb08mdResult> {
    if a.is_empty() {
        return Err(Error::IllegalArgument("DA"));
    }
    let da = a.len() - 1;
    let mut e: Vec<f64> = match acona {
        Acona::B => a.to_vec(),
        Acona::A => sb08my(a, 0.0).0,
    };
    let Some(top) = e.iter().rposition(|&x| x != 0.0) else {
        return Err(Error::Computation { info: 1, reason: "all coefficients are zero" });
    };
    let mut da1 = top;
    let i0 = e.iter().position(|&x| x != 0.0).unwrap();
    let signi0 = if i0 % 2 == 0 { 1.0 } else { -1.0 };
    if i0 != 0 {
        for i in 0..=da1 - i0 {
            e[i] = signi0 * e[i + i0];
        }
        da1 -= i0;
    }
    let signi = if da1 % 2 == 0 { 1.0 } else { -1.0 };
    let nc = da1 + 1;
    if e[0] < 0.0 || e[nc - 1] * signi < 0.0 {
        return Err(Error::Computation { info: 2, reason: "B(s) is not A(-s)*A(s) for a real A(s)" });
    }
    let eps = dlamch(Mach::Eps);
    let mut si = 1.0 / dlamch(Mach::SafeMin);
    // 1-based work array laid out as the Fortran DWORK.
    let lq = 1;
    let lay = lq + nc;
    let lambda = lay + nc;
    let lphi = lambda + nc;
    let ldif = lphi + nc;
    let mut w = vec![0.0; 5 * nc + 1];
    let a0 = e[0];
    let mut binc = 1.0;
    let mut mu = if da1 == 0 { 1.0 } else { (a0 / e[nc - 1].abs()).powf(1.0 / da1 as f64) };
    let mut muj = 1.0;
    for j in 1..=nc {
        a[j - 1] = e[j - 1] * muj / a0;
        e[j - 1] = binc;
        w[lq + j - 1] = binc;
        muj *= mu;
        binc = binc * (nc - j) as f64 / j as f64;
    }
    // A constant B needs no iteration: E = sqrt(B).
    let mut conv = da1 == 0;
    let mut stable = true;
    let mut res = 0.0;
    let mut it = 0;
    while it < 30 && !conv && stable {
        it += 1;
        for j in 0..nc {
            w[lay + j] = a[j];
            w[lphi + j] = w[lq + j];
        }
        let m = da1 / 2;
        let layend = lay + da1;
        let lphend = lphi + da1;
        let xda = a[nc - 1] / w[lq + da1];
        for k in 1..=m {
            w[lay + k] -= w[lphi + 2 * k];
            w[layend - k] -= w[lphend - 2 * k] * xda;
        }
        let mut k = 1;
        while k + 2 <= da1 && stable {
            if w[lphi + k] <= 0.0 {
                stable = false;
            } else {
                let r = w[lphi + k - 1] / w[lphi + k];
                w[lambda + k] = r;
                for t in 0..(da1 - k) / 2 {
                    w[lphi + k + 1 + 2 * t] -= r * w[lphi + k + 2 + 2 * t];
                }
                let r = w[lay + k] / w[lphi + k];
                w[lay + k] = r;
                for t in 0..(da1 - k) / 2 {
                    w[lay + k + 1 + t] -= r * w[lphi + k + 2 + 2 * t];
                }
                k += 1;
            }
        }
        if !stable {
            break;
        }
        if w[lphi + da1 - 1] <= 0.0 {
            stable = false;
            break;
        }
        w[lay + da1 - 1] /= w[lphi + da1 - 1];
        for k in (1..=da1.saturating_sub(2)).rev() {
            let r = w[lambda + k];
            for t in 0..(da1 - k) / 2 {
                w[lay + k + 2 * t] -= r * w[lay + k + 1 + 2 * t];
            }
        }
        w[lay + da1] = xda;
        for j in 0..nc {
            e[j] = w[lq + j];
        }
        let simin1 = si;
        si = w[lq];
        let mut signj = -1.0;
        for j in 1..=da1 {
            let v = 0.5 * (w[lq + j] + signj * w[lay + j]);
            w[lq + j] = v;
            si += v;
            signj = -signj;
        }
        let (dif, tolphi) = sb08my(&e, eps);
        res = 0.0f64;
        for j in 0..nc {
            w[ldif + j] = dif[j] - a[j];
            res = res.max(w[ldif + j].abs());
        }
        if si > simin1 || res < tolphi {
            conv = true;
        }
    }
    mu = 1.0 / mu;
    let sqrta0 = a0.sqrt();
    let sqrtmu = mu.sqrt();
    let mut muj = 1.0;
    let mut sqrtmj = 1.0;
    for j in 0..nc {
        e[j] *= sqrta0 * sqrtmj;
        a[j] *= a0 * muj;
        muj *= mu;
        sqrtmj *= sqrtmu;
    }
    if i0 != 0 {
        for j in (0..nc).rev() {
            e[i0 + j] = e[j];
            a[i0 + j] = signi0 * a[j];
        }
        for j in 0..i0 {
            e[j] = 0.0;
            a[j] = 0.0;
        }
    }
    for v in a.iter_mut().skip(i0 + nc) {
        *v = 0.0;
    }
    e.resize(da + 1, 0.0);
    for v in e.iter_mut().skip(i0 + nc) {
        *v = 0.0;
    }
    if !conv {
        return Err(if stable {
            Error::Computation { info: 3, reason: "no convergence in 30 iterations" }
        } else {
            Error::Computation { info: 4, reason: "last iterate is unstable" }
        });
    }
    Ok(Sb08mdResult { e, res })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example() {
        let mut a = vec![8.0, -6.0, -3.0, 1.0];
        let r = sb08md(Acona::A, &mut a).unwrap();
        let eb = [64.0, -84.0, 21.0, -1.0];
        let ee = [8.0, 14.0, 7.0, 1.0];
        for i in 0..4 {
            assert!((a[i] - eb[i]).abs() < 1e-9);
            assert!((r.e[i] - ee[i]).abs() < 1e-9);
        }
    }

    #[test]
    fn constant_and_errors() {
        let mut a = vec![-3.0];
        let r = sb08md(Acona::A, &mut a).unwrap();
        assert!((r.e[0] - 3.0).abs() < 1e-15);
        assert!(matches!(sb08md(Acona::A, &mut [0.0, 0.0]), Err(Error::Computation { info: 1, .. })));
        assert!(matches!(sb08md(Acona::B, &mut [-1.0]), Err(Error::Computation { info: 2, .. })));
    }
}
