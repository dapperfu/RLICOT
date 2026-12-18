//! AB05SD: closed-loop system for output feedback `u = alpha*F*y + v` (SSS-AB05SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// AB05SD: overwrite `(a, b, c, d)` with the closed-loop `(Ac, Bc, Cc, Dc)`.
///
/// `f` is the m-by-p feedback matrix (FBTYPE = 'O'); `None` means `F = I`
/// (FBTYPE = 'I', then p = m). `d = None` means D = 0 (JOBD = 'Z'). `f` is
/// not referenced when `alpha = 0`. Returns RCOND of `I - alpha*D*F` (1 when
/// D is absent). INFO = 1 (`Error::Computation`) when that matrix is singular.
/// Purpose: Close an output feedback loop around a state-space model.
/// Reference: Req: SSS-AB05SD, plans/20261218_173616_complete-slicot-port.md
pub fn ab05sd(
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: Option<MatMut<'_, f64>>,
    f: Option<MatRef<'_, f64>>,
) -> Result<f64> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if f.is_none() && p != m {
        return Err(Error::IllegalArgument("P"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if let Some(d) = &d {
        if d.nrows() != p || d.ncols() != m {
            return Err(Error::IllegalArgument("D"));
        }
    }
    if let (Some(f), true) = (&f, alpha != 0.0) {
        if f.nrows() != m || f.ncols() != p {
            return Err(Error::IllegalArgument("F"));
        }
    }
    let mut rcond = 1.0;
    if n.max(m.min(p)) == 0 || alpha == 0.0 {
        return Ok(rcond);
    }
    if let Some(d) = d.as_mut() {
        // E = I - alpha*D*F.
        let mut e = Mat::<f64>::zeros(p, p);
        match f {
            None => e.copy_from(d.as_ref() * (-alpha)),
            Some(f) => dgemm(Trans::No, Trans::No, -alpha, d.as_ref(), f, 0.0, e.as_mut()),
        }
        for i in 0..p {
            e[(i, i)] += 1.0;
        }
        let enorm = dlange(Norm::One, e.as_ref());
        let (ipiv, info) = dgetrf(e.as_mut());
        let singular = Error::Computation { info: 1, reason: "I - alpha*D*F is singular" };
        if info.is_some() {
            return Err(singular);
        }
        rcond = dgecon(Norm::One, e.as_ref(), enorm);
        if rcond <= EPS {
            return Err(singular);
        }
        if n > 0 {
            dgetrs(Trans::No, e.as_ref(), &ipiv, c.as_mut());
        }
        dgetrs(Trans::No, e.as_ref(), &ipiv, d.as_mut());
    }
    if n == 0 {
        return Ok(rcond);
    }
    match f {
        None => {
            dgemm(Trans::No, Trans::No, alpha, b.as_ref(), c.as_ref(), 1.0, a.as_mut());
            if let Some(d) = &d {
                let b0 = b.to_owned();
                dgemm(Trans::No, Trans::No, alpha, b0.as_ref(), d.as_ref(), 1.0, b.as_mut());
            }
        }
        Some(f) => {
            let mut w = Mat::<f64>::zeros(n, p);
            dgemm(Trans::No, Trans::No, alpha, b.as_ref(), f, 0.0, w.as_mut());
            dgemm(Trans::No, Trans::No, 1.0, w.as_ref(), c.as_ref(), 1.0, a.as_mut());
            if let Some(d) = &d {
                dgemm(Trans::No, Trans::No, 1.0, w.as_ref(), d.as_ref(), 1.0, b.as_mut());
            }
        }
    }
    Ok(rcond)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;
    use faer::mat;

    fn close(x: &Mat<f64>, y: &Mat<f64>) {
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                assert!((x[(i, j)] - y[(i, j)]).abs() < 1e-12, "({i},{j})");
            }
        }
    }

    #[test]
    fn general_feedback_matches_formulas() {
        let a0 = mat![[1.0, 2.0], [0.0, -1.0]];
        let b0 = mat![[1.0], [2.0]];
        let c0 = mat![[1.0, 0.0], [0.5, 1.0]];
        let d0 = mat![[0.1], [0.2]];
        let f = mat![[0.3, -0.4]];
        let alpha = 2.0;
        let (mut a, mut b, mut c, mut d) = (a0.clone(), b0.clone(), c0.clone(), d0.clone());
        let r = ab05sd(alpha, a.as_mut(), b.as_mut(), c.as_mut(), Some(d.as_mut()), Some(f.as_ref())).unwrap();
        assert!(r > 0.0 && r <= 1.0);
        let e: Mat<f64> = Mat::<f64>::identity(2, 2) - (&d0 * &f) * alpha;
        let ei = e.partial_piv_lu().inverse();
        let cc: Mat<f64> = &ei * &c0;
        let dc: Mat<f64> = &ei * &d0;
        let bf: Mat<f64> = (&b0 * &f) * alpha;
        close(&c, &cc);
        close(&d, &dc);
        close(&a, &(&a0 + &bf * &cc));
        close(&b, &(&b0 + &bf * &dc));
    }

    #[test]
    fn unit_feedback_without_d() {
        let mut a = mat![[1.0, 0.0], [0.0, 2.0]];
        let mut b = mat![[1.0], [1.0]];
        let mut c = mat![[1.0, 1.0]];
        ab05sd(-1.0, a.as_mut(), b.as_mut(), c.as_mut(), None, None).unwrap();
        close(&a, &mat![[0.0, -1.0], [-1.0, 1.0]]);
        let mut d = mat![[1.0]];
        let e = ab05sd(1.0, a.as_mut(), b.as_mut(), c.as_mut(), Some(d.as_mut()), None);
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
    }
}
