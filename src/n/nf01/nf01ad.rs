//! NF01AD: output of a Wiener system (linear part in output normal form
//! followed by a neural network nonlinearity) (SSS-NF01AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::n::nf01::nf01ay::nf01ay;
use crate::t::tb01::{tb01vy, Apply};
use crate::t::tf01::tf01mx;
use faer::{Col, Mat, MatRef};

/// Purpose: Simulate the Wiener system with linear part of order `n`
/// (IPAR(1)) and `nn` neurons (IPAR(2)) for the NSMP-by-M inputs `u`,
/// returning the NSMP-by-L output. `x = (wb(1), ..., wb(L), theta)` with
/// each `wb(i)` of length `nn*(l+2)+1` and theta of length
/// `n*(m+l+1)+l*m` (output normal form, TB01VY with APPLY = 'A').
/// Rationale: The system matrix [A B; C D] is assembled as in the Fortran
/// workspace and simulated with TF01MX from the x0 encoded in theta.
/// Reference: Req: SSS-NF01AD, plans/20261218_173616_complete-slicot-port.md
pub fn nf01ad(l: usize, n: usize, nn: usize, x: &[f64], u: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let (nsmp, m) = (u.nrows(), u.ncols());
    let ntsh = (nn * (l + 2) + 1) * l;
    let lths = n * (m + l + 1) + l * m;
    if x.len() < ntsh + lths {
        return Err(Error::IllegalArgument("X"));
    }
    let mut y = Mat::<f64>::zeros(nsmp, l);
    if nsmp == 0 || l == 0 {
        return Ok(y);
    }
    let mut s = Mat::<f64>::zeros(n + l, n + m);
    let mut x0 = vec![0.0; n];
    {
        let (top, bot) = s.as_mut().split_at_row_mut(n);
        let (a, b) = top.split_at_col_mut(n);
        let (c, d) = bot.split_at_col_mut(n);
        tb01vy(Apply::Bijective, &x[ntsh..ntsh + lths], a, b, c, d, &mut x0)?;
    }
    let mut xc = Col::<f64>::from_fn(n, |i| x0[i]);
    let z = tf01mx(s.as_ref(), u, xc.as_mut())?;
    nf01ay(&[nn as i32], &x[..ntsh], z.as_ref(), y.as_mut())?;
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn static_network_when_n_zero() {
        // n = 0: z = D u, then one neuron per output.
        let (l, nn) = (1, 1);
        let wb = [0.7, 1.3, 0.2, -0.1]; // w, ws, b1, b2
        let mut x = wb.to_vec();
        x.push(0.5); // D (l*m)
        let u = mat![[1.0], [-2.0], [0.3]];
        let y = nf01ad(l, 0, nn, &x, u.as_ref()).unwrap();
        for k in 0..3 {
            let zk = 0.5 * u[(k, 0)];
            let want = -0.1 + 1.3 * (0.7 * zk + 0.2).tanh();
            assert!((y[(k, 0)] - want).abs() < 1e-14);
        }
    }

    #[test]
    fn linear_part_runs_and_rejects_short_x() {
        let (l, n, nn) = (1, 2, 2);
        let len = (nn * (l + 2) + 1) * l + n * (1 + l + 1) + l;
        let x: Vec<f64> = (0..len).map(|i| 0.1 * ((i % 5) as f64) - 0.15).collect();
        let u = mat![[1.0], [0.0], [0.5], [-1.0]];
        let y = nf01ad(l, n, nn, &x, u.as_ref()).unwrap();
        assert_eq!((y.nrows(), y.ncols()), (4, 1));
        assert!(y.col(0).iter().all(|v| v.is_finite()));
        assert!(nf01ad(l, n, nn, &x[..len - 1], u.as_ref()).is_err());
    }
}
