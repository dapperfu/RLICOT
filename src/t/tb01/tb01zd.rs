//! TB01ZD: controllable realization of a single-input system in orthogonal canonical form.
//! Reference: Req: SSS-TB01ZD, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgehrd::dgehrd;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dormhr::dormhr;
use crate::la::dorgqr::dorgqr;
use crate::m::mb01::{mb01pd, MatType, ScaleDir};
use crate::types::{Side, Trans};
use faer::{Col, ColMut, Mat, MatMut};

/// What TB01ZD returns about the transformation Z (Fortran JOBZ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobZ {
    /// 'N': Z is not formed (the returned `z` is empty).
    None,
    /// 'F': Z is returned in factored form (reflectors below the diagonal
    /// of `z`, factors in `tau`), as accepted by DORGQR.
    Factored,
    /// 'I': the orthogonal matrix Z itself is returned.
    Identity,
}

/// Result of [`tb01zd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb01zd {
    /// Order of the controllable realization.
    pub ncont: usize,
    /// `n x n` Z (or its factored form) per [`JobZ`]; `0 x 0` for `JobZ::None`.
    /// For `JobZ::Factored`, entries on and above the diagonal are zero.
    pub z: Mat<f64>,
    /// Scalar factors of the reflectors (zero when B is negligible).
    pub tau: Vec<f64>,
}

/// TB01ZD: reduce the single-input system `(A, b, C)` (`a` is `n x n`, `b`
/// has `n` entries, `c` is `p x n`) to orthogonal canonical form
/// `(Z^T A Z, Z^T b, C Z)` and find the order `ncont` of its controllable
/// part: the leading `ncont x ncont` part of `a` is upper Hessenberg (zeros
/// below its subdiagonal), `b` keeps only `b[0]`, and `c` is `C Z`.
///
/// `tol > 0` is the absolute threshold for negligible subdiagonal entries;
/// `tol <= 0` uses `N*EPS*max(||A||_F, ||b||_1)`.
pub fn tb01zd(
    jobz: JobZ,
    mut a: MatMut<'_, f64>,
    mut b: ColMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
) -> Result<Tb01zd> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let zdim = if jobz == JobZ::None { 0 } else { n };
    let mut out = Tb01zd { ncont: 0, z: Mat::zeros(zdim, zdim), tau: vec![0.0; n] };
    let identity_z = |z: &mut Mat<f64>| {
        if jobz == JobZ::Identity {
            *z = Mat::identity(n, n);
        }
    };
    if n == 0 {
        return Ok(out);
    }
    let anorm = dlange(Norm::Max, a.as_ref());
    let bnorm = dlange(Norm::Max, b.as_ref().as_mat());
    if bnorm == 0.0 {
        identity_z(&mut out.z);
        return Ok(out);
    }
    mb01pd(ScaleDir::Scale, MatType::General, anorm, &[], a.as_mut())?;
    mb01pd(ScaleDir::Scale, MatType::General, bnorm, &[], b.as_mut().as_mat_mut())?;
    let fanorm = dlange(Norm::Frobenius, a.as_ref());
    let fbnorm = dlange(Norm::One, b.as_ref().as_mat());
    let thresh = n as f64 * EPS;
    let mut toldef = if tol <= 0.0 { thresh * fanorm.max(fbnorm) } else { tol };

    if fbnorm <= toldef {
        // B negligible: only undo the scaling.
        mb01pd(ScaleDir::Undo, MatType::General, anorm, &[], a.as_mut())?;
        mb01pd(ScaleDir::Undo, MatType::General, bnorm, &[], b.as_mut().as_mat_mut())?;
        identity_z(&mut out.z);
        return Ok(out);
    }

    // Z1: reflector taking b to b1 * e1, applied to A (both sides) and C.
    let b1;
    let itau;
    if n > 1 {
        let mut alpha = b[0];
        let h = dlarfg(&mut alpha, b.as_mut().subrows_mut(1, n - 1));
        b1 = alpha;
        let mut v = Col::<f64>::zeros(n);
        v[0] = 1.0;
        for i in 1..n {
            v[i] = b[i];
        }
        dlarf(Side::Right, v.as_ref(), h, a.as_mut());
        dlarf(Side::Left, v.as_ref(), h, a.as_mut());
        dlarf(Side::Right, v.as_ref(), h, c.as_mut());
        b[0] = b1;
        out.tau[0] = h;
        itau = 1;
    } else {
        b1 = b[0];
        itau = 0;
    }

    // Z2: Hessenberg reduction of the modified A, applied to C.
    let t = dgehrd(0, n, a.as_mut());
    for (i, &v) in t.iter().enumerate() {
        out.tau[itau + i] = v;
    }
    dormhr(Side::Right, Trans::No, a.as_ref(), &out.tau[itau..], c.as_mut());

    if jobz != JobZ::None {
        let z = &mut out.z;
        for i in 1..n {
            z[(i, 0)] = b[i];
        }
        for j in 0..n.saturating_sub(2) {
            for i in j + 2..n {
                z[(i, j + 1)] = a[(i, j)];
            }
        }
        if jobz == JobZ::Identity {
            dorgqr(z.as_mut(), faer::ColRef::from_slice(&out.tau));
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
    let ncont = j;
    if j < n {
        a[(j, j - 1)] = 0.0;
    }

    mb01pd(ScaleDir::Undo, MatType::Hessenberg, anorm, &[], a.as_mut().submatrix_mut(0, 0, ncont, ncont))?;
    mb01pd(ScaleDir::Undo, MatType::General, bnorm, &[], b.as_mut().subrows_mut(0, 1).as_mat_mut())?;
    if ncont < n {
        mb01pd(ScaleDir::Undo, MatType::General, anorm, &[], a.as_mut().subcols_mut(ncont, n - ncont))?;
    }
    out.ncont = ncont;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn uncontrollable_mode_found() {
        // x3 is decoupled from the input: NCONT = 2.
        let mut a = mat![[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]];
        let mut b = col![1.0, 1.0, 0.0];
        let mut c = mat![[1.0, 0.0, 1.0]];
        let a0 = a.clone();
        let (b0, c0) = (b.clone(), c.clone());
        let r = tb01zd(JobZ::Identity, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 2);
        let z = &r.z;
        let za = z.transpose() * &a0 * z;
        let zb = z.transpose() * &b0;
        let cz = &c0 * z;
        for i in 0..3 {
            for j in 0..3 {
                assert!((za[(i, j)] - a[(i, j)]).abs() < 1e-12, "A({i},{j})");
            }
            assert!((zb[i] - b[i]).abs() < 1e-12);
            assert!((cz[(0, i)] - c[(0, i)]).abs() < 1e-12);
        }
        // Factored form gives the same Z through DORGQR.
        let (mut a2, mut b2, mut c2) = (a0.clone(), b0.clone(), c0.clone());
        let mut f = tb01zd(JobZ::Factored, a2.as_mut(), b2.as_mut(), c2.as_mut(), 0.0).unwrap();
        dorgqr(f.z.as_mut(), faer::ColRef::from_slice(&f.tau));
        assert!((&f.z - z).norm_max() < 1e-14);
    }

    #[test]
    fn zero_b_and_empty() {
        let mut a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut b = col![0.0, 0.0];
        let mut c = Mat::<f64>::zeros(0, 2);
        let r = tb01zd(JobZ::Identity, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 0);
        assert_eq!(r.z, Mat::<f64>::identity(2, 2));
        let r = tb01zd(JobZ::None, Mat::<f64>::zeros(0, 0).as_mut(), Col::<f64>::zeros(0).as_mut(), Mat::<f64>::zeros(1, 0).as_mut(), 0.0).unwrap();
        assert_eq!(r.ncont, 0);
        let mut b = col![1.0];
        assert_eq!(tb01zd(JobZ::None, a.as_mut(), b.as_mut(), c.as_mut(), 0.0), Err(Error::IllegalArgument("B")));
    }
}
