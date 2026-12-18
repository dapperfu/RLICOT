//! TG01DD: orthogonal reduction of a descriptor system pair (C, A - lambda E) to RQ-coordinate form (SSS-TG01DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dgerqf::dgerqf;
use crate::la::dormrq::dormrq;
use crate::t::tg01::OrthAccum;
use crate::types::{Part, Side, Trans};
use faer::MatMut;

/// TG01DD: compute orthogonal `Z` with `e Z` upper trapezoidal (the RQ
/// factorization `e = R Z^T` of the L x N `e`), and overwrite `a <- a Z`,
/// `e <- e Z`, `c <- c Z` (P x N). `z` (N x N) is set or updated by
/// `z <- z Z` according to `compz`; it is not referenced for `None`.
pub fn tg01dd(
    compz: OrthAccum,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut z: MatMut<'_, f64>,
) -> Result<()> {
    let (l, n) = (a.nrows(), a.ncols());
    let p = c.nrows();
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if p > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let ilz = compz != OrthAccum::None;
    if ilz && (z.nrows() != n || z.ncols() != n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if compz == OrthAccum::Init {
        dlaset(Part::Full, 0.0, 1.0, z.as_mut());
    }
    if l == 0 || n == 0 {
        return Ok(());
    }
    let ln = l.min(n);
    let tau = dgerqf(e.as_mut());
    let refl = e.as_ref().subrows(l - ln, ln);
    dormrq(Side::Right, Trans::Yes, refl, &tau, a.as_mut());
    if p > 0 {
        dormrq(Side::Right, Trans::Yes, refl, &tau, c.as_mut());
    }
    if ilz {
        dormrq(Side::Right, Trans::Yes, refl, &tau, z.as_mut());
    }
    for j in 0..n {
        for i in 0..l {
            if j + l < i + n {
                e[(i, j)] = 0.0;
            }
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
        let a0 = mat![[1.0, 2.0, 0.5], [3.0, -1.0, 2.0]];
        let e0 = mat![[2.0, 1.0, 0.0], [1.0, 3.0, 1.0]];
        let c0 = mat![[1.0, 0.0, 2.0]];
        let (mut a, mut e, mut c) = (a0.clone(), e0.clone(), c0.clone());
        let mut z = Mat::<f64>::zeros(3, 3);
        tg01dd(OrthAccum::Init, a.as_mut(), e.as_mut(), c.as_mut(), z.as_mut()).unwrap();
        assert!((&a0 * &z - &a).norm_max() < 1e-12);
        assert!((&e0 * &z - &e).norm_max() < 1e-12);
        assert!((&c0 * &z - &c).norm_max() < 1e-12);
        assert_eq!(e[(0, 0)] + e[(1, 0)] + e[(1, 1)], 0.0);
    }
}
