//! AB07MD: dual of a state-space system (SSS-AB07MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatMut, MatRef};

/// Matrices of the dual system that change shape (`B' `, `C'`, `D'`).
#[derive(Debug, Clone, PartialEq)]
pub struct Dual {
    /// N-by-P input matrix `C'` of the dual.
    pub b: Mat<f64>,
    /// M-by-N output matrix `B'` of the dual.
    pub c: Mat<f64>,
    /// M-by-P feedthrough `D'` (JOBD = 'D'), `None` when D is zero (JOBD = 'Z').
    pub d: Option<Mat<f64>>,
}

/// AB07MD: dual `(A', C', B', D')` of `(A, B, C, D)`. `a` (n-by-n) is
/// transposed in place; the reshaped matrices are returned. Since the Fortran
/// reuses B and C storage across shapes, the Rust returns them as new matrices.
/// Purpose: Form the dual system used by observability/controllability duality.
/// Reference: Req: SSS-AB07MD, plans/20261218_173616_complete-slicot-port.md
pub fn ab07md(
    mut a: MatMut<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: Option<MatRef<'_, f64>>,
) -> Result<Dual> {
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
    if let Some(d) = d {
        if d.nrows() != p || d.ncols() != m {
            return Err(Error::IllegalArgument("D"));
        }
    }
    for j in 0..n {
        for i in j + 1..n {
            let t = a[(i, j)];
            a[(i, j)] = a[(j, i)];
            a[(j, i)] = t;
        }
    }
    Ok(Dual {
        b: c.transpose().to_owned(),
        c: b.transpose().to_owned(),
        d: d.map(|d| d.transpose().to_owned()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn transposes() {
        let mut a = mat![[1.0, 2.0], [3.0, 4.0]];
        let b = mat![[1.0], [2.0]];
        let c = mat![[5.0, 6.0], [7.0, 8.0], [9.0, 0.0]];
        let d = mat![[1.0], [2.0], [3.0]];
        let r = ab07md(a.as_mut(), b.as_ref(), c.as_ref(), Some(d.as_ref())).unwrap();
        assert_eq!(a, mat![[1.0, 3.0], [2.0, 4.0]]);
        assert_eq!(r.b, mat![[5.0, 7.0, 9.0], [6.0, 8.0, 0.0]]);
        assert_eq!(r.c, mat![[1.0, 2.0]]);
        assert_eq!(r.d.unwrap(), mat![[1.0, 2.0, 3.0]]);
        assert!(ab07md(a.as_mut(), c.as_ref(), c.as_ref(), None).is_err());
    }
}
