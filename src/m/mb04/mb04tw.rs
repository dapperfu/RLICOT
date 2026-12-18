//! MB04TW: reduce a submatrix of E to upper triangular form by row Givens
//! rotations, updating A and optionally Q (SSS-MB04TW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::drotg::drotg;
use faer::MatMut;

/// MB04TW: reduce the full-column-rank `nre x nce` submatrix
/// `E(ifire.., ifice..)` (0-based starts) to upper triangular form with row
/// Givens rotations. The rotations act on columns `j+1..n` of `e`, on
/// columns `ifica..n` of `a` and, when given, on the columns of the m x m `q`.
/// `a` and `e` are m x n.
pub fn mb04tw(
    nre: usize,
    nce: usize,
    ifire: usize,
    ifice: usize,
    ifica: usize,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
) -> Result<()> {
    let (m, n) = (e.nrows(), e.ncols());
    if m == 0 || n == 0 || nre == 0 || nce == 0 {
        return Ok(());
    }
    if ifire + nre > m {
        return Err(Error::IllegalArgument("NRE"));
    }
    if ifice + nce > n {
        return Err(Error::IllegalArgument("NCE"));
    }
    if ifica > n {
        return Err(Error::IllegalArgument("IFICA"));
    }
    if a.nrows() != m || a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if let Some(q) = &q {
        if q.nrows() != m || q.ncols() != m {
            return Err(Error::IllegalArgument("Q"));
        }
    }
    for (k, j) in (ifice..ifice + nce).enumerate() {
        let ipvt = ifire + k;
        for i in ipvt + 1..ifire + nre {
            let (mut p, mut r) = (e[(ipvt, j)], e[(i, j)]);
            let g = drotg(&mut p, &mut r);
            e[(ipvt, j)] = p;
            drot_rows(e.as_mut(), ipvt, i, j + 1..n, g.c, g.s);
            e[(i, j)] = 0.0;
            drot_rows(a.as_mut(), ipvt, i, ifica..n, g.c, g.s);
            if let Some(q) = q.as_mut() {
                drot_cols(q.as_mut(), ipvt, i, 0..m, g.c, g.s);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn triangularizes_and_preserves_products() {
        let (m, n) = (5, 4);
        let a0 = Mat::from_fn(m, n, |i, j| ((i * 5 + j * 3) % 7) as f64 - 3.0);
        let e0 = Mat::from_fn(m, n, |i, j| ((i * 2 + j * 5) % 9) as f64 - 4.0);
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut q = Mat::<f64>::identity(m, m);
        mb04tw(3, 2, 1, 1, 0, a.as_mut(), e.as_mut(), Some(q.as_mut())).unwrap();
        assert_eq!((e[(2, 1)], e[(3, 1)], e[(3, 2)]), (0.0, 0.0, 0.0));
        let qa = q.transpose() * &a0;
        assert!((&qa - &a).norm_max() < 1e-12);
        let qe = q.transpose() * &e0;
        for i in 0..m {
            for j in 1..n {
                if !(j <= 2 && i > j) {
                    assert!((qe[(i, j)] - e[(i, j)]).abs() < 1e-12);
                }
            }
        }
        assert!((q.transpose() * &q - Mat::<f64>::identity(m, m)).norm_max() < 1e-14);
    }
}
