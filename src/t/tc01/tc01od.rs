//! TC01OD: dual of a left/right polynomial matrix representation (SSS-TC01OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::Mat;

/// Kind of matrix fraction supplied to [`tc01od`] (Fortran LERI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leri {
    /// Left fraction inv(P(s))*Q(s) ('L'): P is p-by-p.
    Left,
    /// Right fraction Q(s)*inv(P(s)) ('R'): P is m-by-m.
    Right,
}

/// TC01OD: replace a left (right) polynomial matrix representation by its
/// dual right (left) one, i.e. transpose every coefficient matrix.
///
/// `pcoeff[k]` and `qcoeff[k]` hold the coefficient of s**(INDLIM-1-k) of
/// P(s) (porm-by-porm, porm = p for `Left`, m for `Right`) and Q(s)
/// (p-by-m); INDLIM = `qcoeff.len()` >= 1. On exit `pcoeff[k]` is P'(s) and
/// `qcoeff[k]` is the m-by-p Q'(s) of the dual system.
pub fn tc01od(leri: Leri, pcoeff: &mut [Mat<f64>], qcoeff: &mut [Mat<f64>]) -> Result<()> {
    let indlim = qcoeff.len();
    if indlim < 1 {
        return Err(Error::IllegalArgument("INDLIM"));
    }
    let (p, m) = (qcoeff[0].nrows(), qcoeff[0].ncols());
    if qcoeff.iter().any(|q| q.nrows() != p || q.ncols() != m) {
        return Err(Error::IllegalArgument("QCOEFF"));
    }
    let porm = if leri == Leri::Left { p } else { m };
    if pcoeff.len() != indlim || pcoeff.iter().any(|x| x.nrows() != porm || x.ncols() != porm) {
        return Err(Error::IllegalArgument("PCOEFF"));
    }
    for q in qcoeff.iter_mut() {
        *q = q.transpose().to_owned();
    }
    if m == 0 || p == 0 {
        return Ok(());
    }
    for x in pcoeff.iter_mut() {
        *x = x.transpose().to_owned();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn transposes_coefficients() {
        let mut pc = vec![mat![[1.0, 2.0], [3.0, 4.0]]];
        let mut qc = vec![mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]];
        tc01od(Leri::Left, &mut pc, &mut qc).unwrap();
        assert_eq!(pc[0], mat![[1.0, 3.0], [2.0, 4.0]]);
        assert_eq!(qc[0], mat![[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]);
        assert!(tc01od(Leri::Left, &mut pc, &mut qc).is_err());
        assert!(tc01od(Leri::Left, &mut [], &mut []).is_err());
    }
}
