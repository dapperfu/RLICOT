//! TG01CD: orthogonal reduction of a descriptor system pair (A - lambda E, B) to QR-coordinate form (SSS-TG01CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dormqr::dormqr;
use crate::types::{Part, Side, Trans};
use faer::MatMut;

/// How a TG01 routine treats an orthogonal transformation matrix
/// (Fortran COMPQ/COMPZ = 'N', 'U' or 'V', 'I').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrthAccum {
    /// Do not compute it; the matrix is not referenced.
    None,
    /// Multiply the given matrix by the transformation ('U', or 'V' in TG01BD).
    Update,
    /// Initialise the matrix to the identity, then accumulate ('I').
    Init,
}

/// TG01CD: compute orthogonal `Q` with `Q^T e` upper trapezoidal (the
/// QR factorization of the L x N `e`), and overwrite `a <- Q^T a`,
/// `e <- Q^T e`, `b <- Q^T b` (L x M). `q` (L x L) is set or updated by
/// `q <- q Q` according to `compq`; it is not referenced for `None`.
pub fn tg01cd(
    compq: OrthAccum,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
) -> Result<()> {
    let (l, n) = (a.nrows(), a.ncols());
    let m = b.ncols();
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if m > 0 && b.nrows() != l {
        return Err(Error::IllegalArgument("B"));
    }
    let ilq = compq != OrthAccum::None;
    if ilq && (q.nrows() != l || q.ncols() != l) {
        return Err(Error::IllegalArgument("Q"));
    }
    if compq == OrthAccum::Init {
        dlaset(Part::Full, 0.0, 1.0, q.as_mut());
    }
    if l == 0 || n == 0 {
        return Ok(());
    }
    let tau = dgeqrf(e.as_mut());
    dormqr(Side::Left, Trans::Yes, e.as_ref(), &tau, a.as_mut());
    if m > 0 {
        dormqr(Side::Left, Trans::Yes, e.as_ref(), &tau, b.as_mut());
    }
    if ilq {
        dormqr(Side::Right, Trans::No, e.as_ref(), &tau, q.as_mut());
    }
    for j in 0..l.min(n) {
        for i in j + 1..l {
            e[(i, j)] = 0.0;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn transforms_consistently() {
        let a0 = mat![[1.0, 2.0, 0.5], [3.0, -1.0, 2.0], [0.0, 1.0, 1.0]];
        let e0 = mat![[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [4.0, 0.0, 1.0]];
        let b0 = mat![[1.0], [0.0], [2.0]];
        let (mut a, mut e, mut b) = (a0.clone(), e0.clone(), b0.clone());
        let mut q = Mat::<f64>::zeros(3, 3);
        tg01cd(OrthAccum::Init, a.as_mut(), e.as_mut(), b.as_mut(), q.as_mut()).unwrap();
        assert!((&q * &a - &a0).norm_max() < 1e-12);
        assert!((&q * &e - &e0).norm_max() < 1e-12);
        assert!((&q * &b - &b0).norm_max() < 1e-12);
        assert_eq!(e[(2, 0)], 0.0);
        let mut q = Mat::<f64>::zeros(2, 2);
        assert!(tg01cd(OrthAccum::Update, a.as_mut(), e.as_mut(), b.as_mut(), q.as_mut()).is_err());
    }
}
