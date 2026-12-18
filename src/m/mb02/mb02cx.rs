//! MB02CX: bring the first blocks of a generator in proper form (SSS-MB02CX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::m::ma02::ma02fd;
use crate::types::Side;
use faer::{Col, ColMut, MatMut};

/// Storage of a generator (Fortran TYPET).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeT {
    /// 'R': rows of the generator are stored.
    Row,
    /// 'C': columns of the generator are stored.
    Col,
}

/// Modified hyperbolic rotation `x := x/c - (s/c) y`, `y := c y - s x_new`.
pub(crate) fn hyp_rot(c: f64, s: f64, mut x: ColMut<'_, f64>, mut y: ColMut<'_, f64>) {
    for t in 0..x.nrows() {
        x[t] = x[t] / c - s / c * y[t];
        y[t] = c * y[t] - s * x[t];
    }
}

/// MB02CX: reduce the first block of a generator to proper form.
///
/// `TypeT::Row`: `a` is P-by-K (upper triangle used, the strictly lower part
/// is not referenced) and `b` is Q-by-K. `TypeT::Col`: `a` is K-by-P (lower
/// triangle used) and `b` is K-by-Q. `P >= K`. On exit `a` holds the proper
/// generator part and `b` the Householder information for [`mb02cy`](super::mb02cy).
/// Returns `cs` of length `2K + min(K, Q)` (hyperbolic rotation parameters and
/// Householder scalars). Fails with INFO = 1 when the associated matrix is
/// not (numerically) positive definite.
/// Reference: Req: SSS-MB02CX, plans/20261218_173616_complete-slicot-port.md
pub fn mb02cx(typet: TypeT, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Vec<f64>> {
    if typet == TypeT::Col {
        // The column form is the row form of the transposed arrays (DGELQF = DGEQRF^T).
        return mb02cx(TypeT::Row, a.transpose_mut(), b.transpose_mut());
    }
    let (p, k) = (a.nrows(), a.ncols());
    let q = b.nrows();
    if k > p {
        return Err(Error::IllegalArgument("K"));
    }
    if b.ncols() != k {
        return Err(Error::IllegalArgument("B"));
    }
    let mut cs = vec![0.0; 2 * k + k.min(q)];
    if q.min(k) == 0 {
        return Ok(cs);
    }
    let tau = dgeqrf(b.as_mut());
    cs[2 * k..].copy_from_slice(&tau);
    for i in 0..k {
        let m = (i + 1).min(q);
        let (alpha, tau) = if q > 1 {
            let mut alpha = b[(0, i)];
            let tau = dlarfg(&mut alpha, b.as_mut().col_mut(i).subrows_mut(1, m - 1));
            b[(0, i)] = alpha;
            if k > i + 1 {
                let v = Col::from_fn(m, |t| if t == 0 { 1.0 } else { b[(t, i)] });
                dlarf(Side::Left, v.as_ref(), tau, b.as_mut().submatrix_mut(0, i + 1, m, k - i - 1));
            }
            (alpha, tau)
        } else {
            (b[(0, i)], 0.0)
        };
        let mut beta = a[(i, i)];
        let (c, s) = ma02fd(&mut beta, alpha)
            .map_err(|_| Error::Computation { info: 1, reason: "matrix is not positive definite" })?;
        cs[2 * i] = c;
        cs[2 * i + 1] = s;
        hyp_rot(
            c,
            s,
            a.as_mut().row_mut(i).subcols_mut(i, k - i).transpose_mut(),
            b.as_mut().row_mut(0).subcols_mut(i, k - i).transpose_mut(),
        );
        b[(0, i)] = tau;
    }
    Ok(cs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// After reduction the negative part of the first block is gone, so
    /// R = triu(A) satisfies R^T R = A0^T A0 - B0^T B0.
    #[test]
    fn row_preserves_displacement() {
        let a0 = mat![[4.0, 1.0, 0.5], [0.0, 3.0, 0.2], [0.0, 0.0, 2.0]];
        let b0 = mat![[0.5, 0.3, 0.1], [0.2, -0.4, 0.3]];
        let mut a = a0.clone();
        let mut b = b0.clone();
        let cs = mb02cx(TypeT::Row, a.as_mut(), b.as_mut()).unwrap();
        assert_eq!(cs.len(), 8);
        let r = Mat::from_fn(3, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let want = a0.transpose() * &a0 - b0.transpose() * &b0;
        assert!((r.transpose() * &r - want).norm_max() < 1e-13);
    }

    #[test]
    fn col_is_transpose_of_row() {
        let a0 = mat![[4.0, 1.0, 0.5], [0.0, 3.0, 0.2], [0.0, 0.0, 2.0]];
        let b0 = mat![[0.5, 0.3, 0.1], [0.2, -0.4, 0.3]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let cs = mb02cx(TypeT::Row, a.as_mut(), b.as_mut()).unwrap();
        let (mut at, mut bt) = (a0.transpose().to_owned(), b0.transpose().to_owned());
        let cst = mb02cx(TypeT::Col, at.as_mut(), bt.as_mut()).unwrap();
        assert_eq!(cs, cst);
        assert_eq!(a.transpose().to_owned(), at);
        assert_eq!(b.transpose().to_owned(), bt);
    }

    #[test]
    fn errors() {
        let mut a = mat![[1.0]];
        let mut b = mat![[2.0]];
        assert!(matches!(mb02cx(TypeT::Row, a.as_mut(), b.as_mut()), Err(Error::Computation { info: 1, .. })));
        let mut a = Mat::<f64>::zeros(1, 2);
        let mut b = Mat::<f64>::zeros(1, 2);
        assert_eq!(mb02cx(TypeT::Row, a.as_mut(), b.as_mut()), Err(Error::IllegalArgument("K")));
        let mut a = Mat::<f64>::identity(2, 2);
        let mut b = Mat::<f64>::zeros(0, 2);
        assert_eq!(mb02cx(TypeT::Row, a.as_mut(), b.as_mut()).unwrap(), vec![0.0; 4]);
    }
}
