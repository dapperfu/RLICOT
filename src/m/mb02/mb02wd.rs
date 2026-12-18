//! MB02WD: conjugate gradient solution of a symmetric positive definite system (SSS-MB02WD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dsymv::dsymv;
use crate::types::Uplo;
use faer::{ColMut, ColRef, MatRef};

/// How `f(A, x)` is given (Fortran FORM = 'U', 'L' or 'F').
pub enum Mb02wdForm<'a> {
    /// `A x` with symmetric `A`; only the given triangle is referenced.
    Matrix(Uplo, MatRef<'a, f64>),
    /// Implicit mapping: the closure overwrites `x` with `f(A, x)`. It
    /// replaces the Fortran F with its IPAR, DPAR and A, which the closure
    /// captures. An `Err(i)` is returned by MB02WD as INFO = i.
    Function(&'a mut dyn FnMut(&mut [f64]) -> std::result::Result<(), i32>),
}

/// Result of [`mb02wd`]: iterations done, final residual `||Ax - b||_2`
/// (`None` when `itmax == 0`, where the Fortran leaves it unset) and IWARN
/// (1: tolerance not reached in `itmax` iterations; 2: `itmax == 0`).
#[derive(Debug, Clone, PartialEq)]
pub struct Mb02wd {
    pub iterations: usize,
    pub residual: Option<f64>,
    pub iwarn: i32,
}

/// MB02WD: refine `x` (initial guess on entry) by unpreconditioned CG for
/// `f(A, x) = b`. `tol <= 0` selects `n * eps * ||b||_2`.
pub fn mb02wd(mut form: Mb02wdForm<'_>, itmax: usize, b: &[f64], x: &mut [f64], tol: f64) -> Result<Mb02wd> {
    let n = x.len();
    if b.len() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if let Mb02wdForm::Matrix(_, a) = &form {
        if a.nrows() != n || a.ncols() != n {
            return Err(Error::IllegalArgument("A"));
        }
    }
    if n == 0 {
        return Ok(Mb02wd { iterations: 0, residual: Some(0.0), iwarn: 0 });
    }
    if itmax == 0 {
        return Ok(Mb02wd { iterations: 0, residual: None, iwarn: 2 });
    }
    let nrm2 = |v: &[f64]| v.iter().map(|t| t * t).sum::<f64>().sqrt();
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(p, q)| p * q).sum::<f64>();
    let toldef = if tol <= 0.0 { n as f64 * f64::EPSILON * 0.5 * nrm2(b) } else { tol };
    let mut apply = |v: &[f64], out: &mut [f64], form: &mut Mb02wdForm<'_>| -> Result<()> {
        match form {
            Mb02wdForm::Matrix(uplo, a) => {
                dsymv(*uplo, 1.0, *a, ColRef::from_slice(v), 0.0, ColMut::from_slice_mut(out));
                Ok(())
            }
            Mb02wdForm::Function(f) => {
                out.copy_from_slice(v);
                f(out).map_err(|i| Error::Computation { info: i, reason: "F returned an error" })
            }
        }
    };
    let mut r = vec![0.0; n];
    apply(x, &mut r, &mut form)?;
    for i in 0..n {
        r[i] -= b[i];
    }
    let mut q = r.clone();
    let mut aq = vec![0.0; n];
    let mut res = nrm2(&r);
    let mut k = 0;
    let mut iwarn = 0;
    if res > toldef {
        loop {
            apply(&q, &mut aq, &mut form)?;
            let alpha = dot(&q, &r) / dot(&q, &aq);
            for i in 0..n {
                x[i] -= alpha * q[i];
                r[i] -= alpha * aq[i];
            }
            let resold = res;
            res = nrm2(&r);
            if res <= toldef {
                break;
            }
            let beta = (res / resold).powi(2);
            for i in 0..n {
                q[i] = beta * q[i] + r[i];
            }
            k += 1;
            if k >= itmax {
                iwarn = 1;
                break;
            }
        }
    }
    Ok(Mb02wd { iterations: k, residual: Some(res), iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn matrix_and_function_forms() {
        let a = mat![[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let xs = [1.0, -1.0, 2.0];
        let b: Vec<f64> = (0..3).map(|i| (0..3).map(|j| a[(i, j)] * xs[j]).sum()).collect();
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let mut x = [0.0; 3];
            let r = mb02wd(Mb02wdForm::Matrix(uplo, a.as_ref()), 10, &b, &mut x, 0.0).unwrap();
            assert_eq!(r.iwarn, 0);
            assert!(x.iter().zip(&xs).all(|(p, q)| (p - q).abs() < 1e-12));
        }
        let mut f = |v: &mut [f64]| {
            let w: Vec<f64> = (0..3).map(|i| (0..3).map(|j| a[(i, j)] * v[j]).sum()).collect();
            v.copy_from_slice(&w);
            Ok(())
        };
        let mut x = [0.0; 3];
        mb02wd(Mb02wdForm::Function(&mut f), 10, &b, &mut x, 0.0).unwrap();
        assert!(x.iter().zip(&xs).all(|(p, q)| (p - q).abs() < 1e-12));
        let mut x = [0.0; 3];
        let r = mb02wd(Mb02wdForm::Matrix(Uplo::Upper, a.as_ref()), 1, &b, &mut x, 0.0).unwrap();
        assert_eq!((r.iterations, r.iwarn), (1, 1));
        let mut bad = |_: &mut [f64]| Err(3);
        let e = mb02wd(Mb02wdForm::Function(&mut bad), 5, &b, &mut x, 0.0);
        assert!(matches!(e, Err(Error::Computation { info: 3, .. })));
    }
}
