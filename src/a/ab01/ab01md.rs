//! AB01MD: controllable realization for single-input systems (SSS-AB01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgehrd::dgehrd;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dorgqr::dorgqr;
use crate::m::mb01::{mb01pd, MatType, ScaleDir};
use crate::types::Side;
use faer::{Col, ColMut, Mat, MatMut};

/// What AB01MD returns about the transformation Z (Fortran JOBZ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab01mdJobz {
    /// 'N': do not form Z or keep the reflectors.
    None,
    /// 'F': keep the reflectors in factored form (below the diagonal of Z, with TAU).
    Factored,
    /// 'I': return the orthogonal matrix Z.
    Identity,
}

/// Result of [`ab01md`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab01md {
    /// Order of the controllable part.
    pub ncont: usize,
    /// `n x n` Z (`Identity`), reflector vectors below its diagonal
    /// (`Factored`, other entries zero), or `0 x 0` (`None`).
    pub z: Mat<f64>,
    /// Scalar factors of the elementary reflectors (length `n`).
    pub tau: Col<f64>,
}

/// AB01MD: reduce the single-input pair `(a, b)` to orthogonal canonical form
/// `Z'*A*Z` (upper Hessenberg in its leading `ncont x ncont` part, elements
/// below the first subdiagonal zero) and `Z'*b = [b1; 0]`, where `ncont` is
/// the order of the controllable part. `tol > 0` is an absolute tolerance for
/// negligible elements; otherwise `n*EPS*max(norm(A), norm(b))` is used.
/// Purpose: Staircase (Hessenberg) form of a single-input system.
/// Rationale: Ported faithfully because Z and TAU are returned in LAPACK reflector form.
/// Reference: Req: SSS-AB01MD, plans/20261218_173616_complete-slicot-port.md
pub fn ab01md(jobz: Ab01mdJobz, mut a: MatMut<'_, f64>, mut b: ColMut<'_, f64>, tol: f64) -> Result<Ab01md> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let ljobz = jobz != Ab01mdJobz::None;
    let zn = if ljobz { n } else { 0 };
    let mut out = Ab01md { ncont: 0, z: Mat::zeros(zn, zn), tau: Col::zeros(n) };
    if n == 0 {
        return Ok(out);
    }
    let anorm = a.as_ref().norm_max();
    let bnorm = b.as_ref().norm_max();
    if jobz == Ab01mdJobz::Identity {
        out.z = Mat::identity(n, n);
    }
    if bnorm == 0.0 {
        return Ok(out);
    }
    mb01pd(ScaleDir::Scale, MatType::General, anorm, &[], a.as_mut())?;
    mb01pd(ScaleDir::Scale, MatType::General, bnorm, &[], b.as_mut().as_mat_mut())?;
    let fanorm = a.as_ref().norm_l2();
    let fbnorm: f64 = (0..n).map(|i| b[i].abs()).sum();
    let thresh = n as f64 * EPS;
    let mut toldef = if tol <= 0.0 { thresh * fanorm.max(fbnorm) } else { tol };
    if fbnorm > toldef {
        let mut itau = 0;
        let mut b1 = b[0];
        if n > 1 {
            let h = dlarfg(&mut b1, b.as_mut().subrows_mut(1, n - 1));
            let mut v = b.as_ref().to_owned();
            v[0] = 1.0;
            dlarf(Side::Right, v.as_ref(), h, a.as_mut());
            dlarf(Side::Left, v.as_ref(), h, a.as_mut());
            b[0] = b1;
            out.tau[0] = h;
            itau = 1;
        }
        let th = dgehrd(0, n, a.as_mut());
        out.tau.as_mut().subrows_mut(itau, n - 1).copy_from(&th);
        if ljobz {
            if jobz == Ab01mdJobz::Identity {
                out.z.fill(0.0);
            }
            for i in 1..n {
                out.z[(i, 0)] = b[i];
            }
            for j in 0..n.saturating_sub(2) {
                for i in j + 2..n {
                    out.z[(i, j + 1)] = a[(i, j)];
                }
            }
            if jobz == Ab01mdJobz::Identity {
                dorgqr(out.z.as_mut(), out.tau.as_ref());
            }
        }
        for j in 0..n.saturating_sub(2) {
            for i in j + 2..n {
                a[(i, j)] = 0.0;
            }
        }
        for i in 1..n {
            b[i] = 0.0;
        }
        if tol <= 0.0 {
            toldef = thresh * fanorm.max(b1.abs());
        }
        let mut j = 1;
        while j < n && a[(j, j - 1)].abs() > toldef {
            j += 1;
        }
        out.ncont = j;
        if j < n {
            a[(j, j - 1)] = 0.0;
        }
        mb01pd(ScaleDir::Undo, MatType::Hessenberg, anorm, &[], a.as_mut().submatrix_mut(0, 0, j, j))?;
        mb01pd(ScaleDir::Undo, MatType::General, bnorm, &[], b.as_mut().subrows_mut(0, 1).as_mat_mut())?;
        if j < n {
            mb01pd(ScaleDir::Undo, MatType::General, anorm, &[], a.as_mut().submatrix_mut(0, j, n, n - j))?;
        }
    } else {
        mb01pd(ScaleDir::Undo, MatType::General, anorm, &[], a.as_mut())?;
        mb01pd(ScaleDir::Undo, MatType::General, bnorm, &[], b.as_mut().as_mat_mut())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn uncontrollable_mode_and_similarity() {
        // x3 is not reachable from b.
        let a0 = mat![[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]];
        let b0 = col![1.0, 1.0, 0.0];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let r = ab01md(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 2);
        let zaz = r.z.transpose() * &a0 * &r.z;
        assert!((&zaz - &a).norm_max() < 1e-12);
        let zb = r.z.transpose() * &b0;
        assert!((&zb - &b).norm_max() < 1e-12);
        let mut b = col![0.0, 0.0, 0.0];
        let r = ab01md(Ab01mdJobz::Factored, a.as_mut(), b.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 0);
        assert_eq!(r.z, Mat::<f64>::zeros(3, 3));
    }
}
