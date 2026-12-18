//! TF01QD: Markov parameters of a system given by a transfer function matrix (SSS-TF01QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// TF01QD: compute `M(1..n)` of `G(z)` (`nc x nb`, `nc = h.nrows()`), whose
/// `(i, j)` element has order `iord[i*nb + j]`, numerator `ma` and denominator
/// `ar` coefficients stored consecutively row by row. On exit
/// `h[(i, (k-1)*nb + j)]` holds element `(i, j)` of `M(k)`; `h` is `nc x n*nb`.
///
/// Purpose: Port of SLICOT TF01QD.
/// Rationale: `M(k) = MA(k) - sum_{l<k} AR(l) M(k-l)` for `k <= r`, and `-sum_{l<=r} AR(l) M(k-l)` after.
/// Constraints: An order larger than `n` is truncated to the first `n` parameters (the Fortran would write past H).
/// Reference: Req: SSS-TF01QD, plans/20261218_173616_complete-slicot-port.md
pub fn tf01qd(nb: usize, n: usize, iord: &[usize], ar: &[f64], ma: &[f64], mut h: MatMut<'_, f64>) -> Result<()> {
    let nc = h.nrows();
    if iord.len() != nc * nb {
        return Err(Error::IllegalArgument("IORD"));
    }
    let na: usize = iord.iter().sum();
    if ar.len() < na {
        return Err(Error::IllegalArgument("AR"));
    }
    if ma.len() < na {
        return Err(Error::IllegalArgument("MA"));
    }
    if h.ncols() != n * nb {
        return Err(Error::IllegalArgument("H"));
    }
    let mut nl = 0;
    for i in 0..nc {
        for j in 0..nb {
            let r = iord[i * nb + j];
            let (a, m) = (&ar[nl..nl + r], &ma[nl..nl + r]);
            for k in 0..n {
                let mut v = if k < r { m[k] } else { 0.0 };
                for l in 1..=k.min(r) {
                    v -= a[l - 1] * h[(i, (k - l) * nb + j)];
                }
                h[(i, k * nb + j)] = v;
            }
            nl += r;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_order() {
        // G(z) = 2 / (z - 0.5): M(k) = 2 * 0.5^(k-1).
        let mut h = faer::Mat::<f64>::zeros(1, 4);
        tf01qd(1, 4, &[1], &[-0.5], &[2.0], h.as_mut()).unwrap();
        for k in 0..4 {
            assert!((h[(0, k)] - 2.0 * 0.5f64.powi(k as i32)).abs() < 1e-15);
        }
        assert!(tf01qd(1, 4, &[2], &[-0.5], &[2.0], h.as_mut()).is_err());
    }
}
