//! MB02XD: solve A'A X = B (or f(A) X = B) by Cholesky factorization (SSS-MB02XD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::level3::dsyrk;
use crate::m::ma02::{ma02dd_pack, ma02dd_unpack};
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Storage scheme of the symmetric matrix A'A (Fortran STOR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stor {
    /// 'F': full N-by-N storage.
    Full,
    /// 'P': packed column-wise storage of one triangle, length N(N+1)/2.
    Packed,
}

/// The symmetric matrix A'A, or its Cholesky factor, in one triangle.
#[derive(Debug, Clone, PartialEq)]
pub enum Ata {
    Full(Mat<f64>),
    Packed(Vec<f64>),
}

/// User routine for the function form: fills the `uplo` triangle of the
/// given `Ata` (already allocated in the requested storage, order N) with
/// f(A). Its parameters (Fortran IPAR, DPAR, A, DWORK) are captured by the
/// closure. A positive `Err(k)` makes MB02XD fail with INFO = N + k.
pub type AtaFn<'a> = &'a mut dyn FnMut(Uplo, &mut Ata) -> std::result::Result<(), i32>;

/// How A is given to MB02XD (Fortran FORM).
pub enum Form<'a> {
    /// 'S': the M-by-N matrix A itself.
    Standard(MatRef<'a, f64>),
    /// 'F': a routine computing f(A) = A'A.
    Function(AtaFn<'a>),
}

/// MB02XD: solves `A'A X = B` (FORM 'S') or `f(A) X = B` (FORM 'F') with
/// `A'A` positive definite, by Cholesky factorization. `b` (N-by-NRHS) is
/// overwritten by X. Returns the Cholesky factor of A'A in the `uplo`
/// triangle and the storage `stor` (the other triangle of a full result is
/// zero). If N = 0, or A has no rows in standard form, `b` is unchanged and
/// a zero matrix is returned.
/// Errors: INFO = i if the (i,i) element of the factor is zero (A'A
/// singular); INFO = N + k if the user routine returned `Err(k)`.
pub fn mb02xd(form: Form<'_>, stor: Stor, uplo: Uplo, mut b: MatMut<'_, f64>) -> Result<Ata> {
    let n = b.nrows();
    if let Form::Standard(a) = &form {
        if a.ncols() != n {
            return Err(Error::IllegalArgument("A"));
        }
    }
    let mut ata = match stor {
        Stor::Full => Ata::Full(Mat::zeros(n, n)),
        Stor::Packed => Ata::Packed(vec![0.0; n * (n + 1) / 2]),
    };
    if n == 0 {
        return Ok(ata);
    }
    match form {
        Form::Standard(a) => {
            if a.nrows() == 0 {
                return Ok(ata);
            }
            let mut full = Mat::<f64>::zeros(n, n);
            dsyrk(uplo, Trans::Yes, 1.0, a, 0.0, full.as_mut());
            ata = match stor {
                Stor::Full => Ata::Full(full),
                Stor::Packed => {
                    let mut p = vec![0.0; n * (n + 1) / 2];
                    ma02dd_pack(uplo, full.as_ref(), &mut p)?;
                    Ata::Packed(p)
                }
            };
        }
        Form::Function(f) => {
            if let Err(k) = f(uplo, &mut ata) {
                return Err(Error::Computation { info: n as i32 + k, reason: "user routine F failed" });
            }
            let ok = match &ata {
                Ata::Full(m) => m.nrows() == n && m.ncols() == n,
                Ata::Packed(p) => p.len() >= n * (n + 1) / 2,
            };
            if !ok {
                return Err(Error::IllegalArgument("ATA"));
            }
        }
    }
    let singular = |e: Error| match e {
        Error::Computation { info, .. } => {
            Error::Computation { info, reason: "A'A is not positive definite" }
        }
        e => e,
    };
    match &mut ata {
        Ata::Full(m) => {
            dpotrf(uplo, m.as_mut()).map_err(singular)?;
            dpotrs(uplo, m.as_ref(), b.as_mut());
        }
        Ata::Packed(p) => {
            let mut full = Mat::<f64>::zeros(n, n);
            ma02dd_unpack(uplo, p, full.as_mut())?;
            dpotrf(uplo, full.as_mut()).map_err(singular)?;
            ma02dd_pack(uplo, full.as_ref(), p)?;
            dpotrs(uplo, full.as_ref(), b.as_mut());
        }
    }
    Ok(ata)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn normal_equations() {
        let a = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let x = mat![[1.0], [-1.0]];
        let ata: Mat<f64> = a.transpose() * &a;
        let rhs: Mat<f64> = &ata * &x;
        for stor in [Stor::Full, Stor::Packed] {
            for uplo in [Uplo::Upper, Uplo::Lower] {
                let mut b = rhs.clone();
                mb02xd(Form::Standard(a.as_ref()), stor, uplo, b.as_mut()).unwrap();
                assert!((&b - &x).norm_max() < 1e-12);
                let mut b = rhs.clone();
                let mut f = |u: Uplo, t: &mut Ata| -> std::result::Result<(), i32> {
                    match t {
                        Ata::Full(m) => m.copy_from(&ata),
                        Ata::Packed(p) => ma02dd_pack(u, ata.as_ref(), p).unwrap(),
                    }
                    Ok(())
                };
                mb02xd(Form::Function(&mut f), stor, uplo, b.as_mut()).unwrap();
                assert!((&b - &x).norm_max() < 1e-12);
            }
        }
        let mut b = rhs.clone();
        let mut g = |_: Uplo, _: &mut Ata| -> std::result::Result<(), i32> { Err(3) };
        let e = mb02xd(Form::Function(&mut g), Stor::Full, Uplo::Upper, b.as_mut()).unwrap_err();
        assert!(matches!(e, Error::Computation { info: 5, .. }));
        let s = mat![[1.0, 0.0], [1.0, 0.0]];
        let e = mb02xd(Form::Standard(s.as_ref()), Stor::Full, Uplo::Upper, b.as_mut()).unwrap_err();
        assert!(matches!(e, Error::Computation { info: 2, .. }));
    }
}
