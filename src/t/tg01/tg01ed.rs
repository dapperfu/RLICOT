//! TG01ED: SVD-like coordinate form of a descriptor system pair (A-lambda E) (SSS-TG01ED).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgesvd::dgesvd_full;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use faer::{Mat, MatMut};

/// Whether TG01ED also reduces the A22 block (Fortran JOBA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tg01edJob {
    /// 'N': do not reduce A22.
    NoReduce,
    /// 'R': reduce A22 to SVD-like diagonal form.
    Reduce,
}

/// Orthogonal transformations and ranks returned by [`tg01ed`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tg01ed {
    /// L-by-L left transformation Q.
    pub q: Mat<f64>,
    /// N-by-N right transformation Z.
    pub z: Mat<f64>,
    /// Effective rank of E.
    pub ranke: usize,
    /// Effective rank of A22 (`None` for `NoReduce`, where it is not referenced).
    pub rnka22: Option<usize>,
}

/// TG01ED: orthogonal Q, Z such that Q'*E*Z = diag(Er, 0) with Er diagonal
/// (singular values of E) and, for `Reduce`, A22 of Q'*A*Z equal to
/// diag(Ar, 0). `a`, `e` (L-by-N), `b` (L-by-M), `c` (P-by-N) are
/// overwritten by Q'AZ, Q'EZ, Q'B, CZ. `tol` < 1; `tol <= 0` selects
/// EPS*L*N.
/// Rationale: The SVD of A22 is taken directly instead of the Fortran
/// QR/LQ + MB03UD sequence; both give an SVD of A22, so results agree up
/// to the sign of singular vectors, which LAPACK does not fix either.
/// Errors: `Computation { info: 1 }` when an SVD does not converge.
/// Reference: Req: SSS-TG01ED, plans/20261218_173616_complete-slicot-port.md
pub fn tg01ed(
    joba: Tg01edJob,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Tg01ed> {
    let (l, n) = (a.nrows(), a.ncols());
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != l && b.ncols() > 0 {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n && c.nrows() > 0 {
        return Err(Error::IllegalArgument("C"));
    }
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let reda = joba == Tg01edJob::Reduce;
    if l == 0 || n == 0 {
        return Ok(Tg01ed { q: Mat::identity(l, l), z: Mat::identity(n, n), ranke: 0, rnka22: reda.then_some(0) });
    }
    let fail = Error::Computation { info: 1, reason: "SVD did not converge" };
    let ln = l.min(n);
    let epsm = dlamch(Mach::Eps);
    let toldef = if tol <= 0.0 { epsm * (l * n) as f64 } else { tol };
    let svlmax = dlange(Norm::Frobenius, e.as_ref()).max(dlange(Norm::Frobenius, a.as_ref()));

    let svd = dgesvd_full(e.as_ref()).ok_or(fail.clone())?;
    let mut q = svd.u;
    let mut z = svd.vt.transpose().to_owned();
    let mut ranke = 0;
    if svd.s[0] > svlmax * epsm {
        ranke = 1;
        while ranke < ln && svd.s[ranke] >= svd.s[0] * toldef {
            ranke += 1;
        }
    }
    if ranke > 0 {
        let t = q.transpose() * a.as_ref() * &z;
        a.copy_from(&t);
        if b.ncols() > 0 {
            let t = q.transpose() * b.as_ref();
            b.copy_from(&t);
        }
        if c.nrows() > 0 {
            let t = c.as_ref() * &z;
            c.copy_from(&t);
        }
    }

    let mut rnka22 = None;
    let mut sa: Vec<f64> = vec![];
    let r = ranke;
    if reda {
        let (la22, na22) = (l - r, n - r);
        let mut rk = 0;
        if la22.min(na22) > 0 {
            let s2 = dgesvd_full(a.as_ref().submatrix(r, r, la22, na22)).ok_or(fail)?;
            let u = s2.u;
            let v = s2.vt.transpose().to_owned();
            if s2.s[0] > svlmax * epsm {
                rk = 1;
                while rk < s2.s.len() && s2.s[rk] > svlmax * toldef {
                    rk += 1;
                }
            }
            let t = u.transpose() * a.as_ref().submatrix(r, 0, la22, r);
            a.as_mut().submatrix_mut(r, 0, la22, r).copy_from(&t);
            let t = a.as_ref().submatrix(0, r, r, na22) * &v;
            a.as_mut().submatrix_mut(0, r, r, na22).copy_from(&t);
            if b.ncols() > 0 {
                let t = u.transpose() * b.as_ref().subrows(r, la22);
                b.as_mut().subrows_mut(r, la22).copy_from(&t);
            }
            if c.nrows() > 0 {
                let t = c.as_ref().subcols(r, na22) * &v;
                c.as_mut().subcols_mut(r, na22).copy_from(&t);
            }
            let t = q.as_ref().subcols(r, la22) * &u;
            q.as_mut().subcols_mut(r, la22).copy_from(&t);
            let t = z.as_ref().subcols(r, na22) * &v;
            z.as_mut().subcols_mut(r, na22).copy_from(&t);
            sa = s2.s;
        }
        for j in r..n {
            for i in r..l {
                a[(i, j)] = 0.0;
            }
        }
        for i in 0..rk {
            a[(r + i, r + i)] = sa[i];
        }
        rnka22 = Some(rk);
    }
    for j in 0..n {
        for i in 0..l {
            e[(i, j)] = 0.0;
        }
    }
    for i in 0..ranke {
        e[(i, i)] = svd.s[i];
    }
    Ok(Tg01ed { q, z, ranke, rnka22 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn transforms_are_consistent() {
        let a0 = mat![[-1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, 2.0], [1.0, 1.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]];
        let e0 = mat![[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0], [3.0, 9.0, 6.0, 3.0], [0.0, 0.0, 2.0, 0.0]];
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut b = Mat::<f64>::zeros(4, 0);
        let mut c = Mat::<f64>::zeros(0, 4);
        let r = tg01ed(Tg01edJob::Reduce, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
        assert_eq!((r.ranke, r.rnka22), (3, Some(1)));
        let ra = r.q.transpose() * &a0 * &r.z;
        let re = r.q.transpose() * &e0 * &r.z;
        for i in 0..4 {
            for j in 0..4 {
                assert!((ra[(i, j)] - a[(i, j)]).abs() < 1e-12);
                assert!((re[(i, j)] - e[(i, j)]).abs() < 1e-12);
            }
        }
        assert!((e[(0, 0)] - 11.8494).abs() < 1e-4);
        assert!(tg01ed(Tg01edJob::NoReduce, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), 1.0).is_err());
    }
}
