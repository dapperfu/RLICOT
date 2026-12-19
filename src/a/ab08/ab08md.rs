//! AB08MD: normal rank of the transfer function matrix of a state-space system (SSS-AB08MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab08::ab08nx;
use crate::error::{Error, Result};
use crate::t::tb01::{tb01id, BalanceJob};
use faer::{Mat, MatRef};

/// AB08MD: normal rank of `G(s) = C*(sI-A)^-1*B + D`. `a` is `n x n`,
/// `b` `n x m`, `c` `p x n`, `d` `p x m` (not modified). `equil` balances
/// the compound matrix with TB01ID first; `tol` is the rank tolerance
/// (raised to `sqrt((n+p)(n+m))*eps` when smaller).
/// Purpose: Normal rank computation of SLICOT chapter AB.
/// Rationale: Uses the same AB08NX reduction as the Fortran, so rank decisions agree.
/// Reference: Req: SSS-AB08MD, plans/20261218_173616_complete-slicot-port.md
pub fn ab08md(equil: bool, a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>, tol: f64) -> Result<usize> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if m.min(p) == 0 {
        return Ok(0);
    }
    let mut w = Mat::<f64>::zeros(n + p, n + m);
    w.as_mut().submatrix_mut(0, 0, n, m).copy_from(b);
    w.as_mut().submatrix_mut(n, 0, p, m).copy_from(d);
    w.as_mut().submatrix_mut(0, m, n, n).copy_from(a);
    w.as_mut().submatrix_mut(n, m, p, n).copy_from(c);
    if equil {
        let (top, bot) = w.as_mut().split_at_row_mut(n);
        let (tb, ta) = top.split_at_col_mut(m);
        let (_, bc) = bot.split_at_col_mut(m);
        tb01id(BalanceJob::All, 0.0, ta, tb, bc)?;
    }
    let thresh = (((n + p) * (n + m)) as f64).sqrt() * f64::EPSILON;
    let toler = if tol < thresh { thresh } else { tol };
    let svlmax = w.norm_l2();
    let (mut ro, mut sigma, mut ninfz) = (p, 0, 0);
    let mut infz = vec![0usize; n];
    let mut kronl = vec![0usize; n + 1];
    let r = ab08nx(n, m, p, &mut ro, &mut sigma, svlmax, w.as_mut(), &mut ninfz, &mut infz, &mut kronl, toler)?;
    Ok(r.mu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn ranks() {
        let a = mat![[-1.0, 0.0], [0.0, -2.0]];
        let b = mat![[1.0, 2.0], [1.0, 2.0]];
        let c = mat![[1.0, 0.0], [0.0, 1.0]];
        let d = Mat::<f64>::zeros(2, 2);
        // Columns of B are dependent, so G has rank 1.
        assert_eq!(ab08md(false, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.0).unwrap(), 1);
        let b2 = mat![[1.0, 0.0], [0.0, 1.0]];
        assert_eq!(ab08md(true, a.as_ref(), b2.as_ref(), c.as_ref(), d.as_ref(), 0.0).unwrap(), 2);
        assert_eq!(ab08md(false, a.as_ref(), Mat::<f64>::zeros(2, 0).as_ref(), c.as_ref(), Mat::<f64>::zeros(2, 0).as_ref(), 0.0).unwrap(), 0);
    }
}
