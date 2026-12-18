//! TF01RD: Markov parameters of a state-space system (SSS-TF01RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{MatMut, MatRef};

/// TF01RD: compute `M(k) = C A^(k-1) B` for `k = 1..n` into `h`
/// (`nc x n*nb`), `M(k)` in columns `(k-1)*nb .. k*nb`. When any of
/// `na`, `nb`, `nc`, `n` is zero, `h` is not referenced.
///
/// Purpose: Port of SLICOT TF01RD.
/// Reference: Req: SSS-TF01RD, plans/20261218_173616_complete-slicot-port.md
pub fn tf01rd(n: usize, a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, mut h: MatMut<'_, f64>) -> Result<()> {
    let na = a.nrows();
    let (nb, nc) = (b.ncols(), c.nrows());
    if a.ncols() != na {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != na {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != na {
        return Err(Error::IllegalArgument("C"));
    }
    if h.nrows() != nc || h.ncols() != n * nb {
        return Err(Error::IllegalArgument("H"));
    }
    if na.min(nb).min(nc).min(n) == 0 {
        return Ok(());
    }
    let mut ca = c.to_owned();
    for k in 0..n {
        dgemm(Trans::No, Trans::No, 1.0, ca.as_ref(), b, 0.0, h.as_mut().submatrix_mut(0, k * nb, nc, nb));
        if k + 1 != n {
            ca = &ca * a;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn markov() {
        let a = mat![[0.5, 1.0], [0.0, 2.0]];
        let b = mat![[0.0], [1.0]];
        let c = mat![[1.0, 0.0]];
        let mut h = faer::Mat::<f64>::zeros(1, 3);
        tf01rd(3, a.as_ref(), b.as_ref(), c.as_ref(), h.as_mut()).unwrap();
        assert_eq!(h, mat![[0.0, 1.0, 2.5]]);
        assert!(tf01rd(2, a.as_ref(), b.as_ref(), c.as_ref(), h.as_mut()).is_err());
    }
}
