//! AG07BD: inverse of a descriptor system (SSS-AG07BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatRef};

/// Matrices `(Ai - lambda*Ei, Bi, Ci, Di)` of the inverse descriptor system.
#[derive(Debug, Clone)]
pub struct InverseSystem {
    pub ai: Mat<f64>,
    pub ei: Mat<f64>,
    pub bi: Mat<f64>,
    pub ci: Mat<f64>,
    pub di: Mat<f64>,
}

/// AG07BD: form the inverse of the descriptor system `(A - lambda*E, B, C, D)`:
///
/// ```text
/// Ei = [E 0; 0 0], Ai = [A B; C D], Bi = [0; -I], Ci = [0 I], Di = 0.
/// ```
///
/// `e = None` means E is the identity (Fortran JOBE = 'I'). A is `n x n`,
/// B `n x m`, C `m x n`, D `m x m`. No invertibility test is made.
pub fn ag07bd(
    a: MatRef<'_, f64>,
    e: Option<MatRef<'_, f64>>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
) -> Result<InverseSystem> {
    let n = a.nrows();
    let m = d.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if let Some(e) = e {
        if e.nrows() != n || e.ncols() != n {
            return Err(Error::IllegalArgument("E"));
        }
    }
    if b.nrows() != n || b.ncols() != m {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    let nm = n + m;
    let ai = Mat::from_fn(nm, nm, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => b[(i, j - n)],
        (false, true) => c[(i - n, j)],
        (false, false) => d[(i - n, j - n)],
    });
    let ei = Mat::from_fn(nm, nm, |i, j| {
        if i >= n || j >= n {
            0.0
        } else {
            match e {
                Some(e) => e[(i, j)],
                None => f64::from(u8::from(i == j)),
            }
        }
    });
    let bi = Mat::from_fn(nm, m, |i, j| if i >= n && i - n == j { -1.0 } else { 0.0 });
    let ci = Mat::from_fn(m, nm, |i, j| if j >= n && j - n == i { 1.0 } else { 0.0 });
    let di = Mat::zeros(m, m);
    Ok(InverseSystem { ai, ei, bi, ci, di })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_e_structure() {
        let a = Mat::from_fn(2, 2, |i, j| (i * 2 + j) as f64 + 1.0);
        let b = Mat::from_fn(2, 1, |i, _| 10.0 + i as f64);
        let c = Mat::from_fn(1, 2, |_, j| 20.0 + j as f64);
        let d = Mat::from_fn(1, 1, |_, _| 5.0);
        let s = ag07bd(a.as_ref(), None, b.as_ref(), c.as_ref(), d.as_ref()).unwrap();
        assert_eq!(s.ai[(0, 1)], 2.0);
        assert_eq!(s.ai[(1, 2)], 11.0);
        assert_eq!(s.ai[(2, 1)], 21.0);
        assert_eq!(s.ai[(2, 2)], 5.0);
        assert_eq!(s.ei[(1, 1)], 1.0);
        assert_eq!(s.ei[(2, 2)], 0.0);
        assert_eq!(s.ei[(0, 1)], 0.0);
        assert_eq!(s.bi[(2, 0)], -1.0);
        assert_eq!(s.bi[(0, 0)], 0.0);
        assert_eq!(s.ci[(0, 2)], 1.0);
        assert_eq!(s.ci[(0, 0)], 0.0);
        assert_eq!(s.di[(0, 0)], 0.0);
    }

    #[test]
    fn general_e_and_bad_dims() {
        let a = Mat::<f64>::zeros(2, 2);
        let e = Mat::from_fn(2, 2, |i, j| (i + 3 * j) as f64);
        let b = Mat::<f64>::zeros(2, 1);
        let c = Mat::<f64>::zeros(1, 2);
        let d = Mat::<f64>::zeros(1, 1);
        let s = ag07bd(a.as_ref(), Some(e.as_ref()), b.as_ref(), c.as_ref(), d.as_ref()).unwrap();
        assert_eq!(s.ei[(1, 0)], 1.0);
        assert_eq!(s.ei[(0, 1)], 3.0);
        assert_eq!(s.ei[(2, 0)], 0.0);
        let bad = Mat::<f64>::zeros(3, 1);
        assert!(ag07bd(a.as_ref(), None, bad.as_ref(), c.as_ref(), d.as_ref()).is_err());
    }
}
