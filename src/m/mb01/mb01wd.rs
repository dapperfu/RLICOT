//! MB01WD: residual-type formulas of Lyapunov equations (SSS-MB01WD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01yd::mb01yd;
use super::mb01zd::mb01zd;
use crate::error::{Error, Result};
use crate::la::aux::{dlascl, dlaset};
use crate::la::level3::{dsyrk, dtrmm};
use crate::types::{Diag, Dico, Part, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// MB01WD: with `op(M) = M` (`Trans::No`) or `M^T`, on the `uplo` triangle of `r`
///
/// * `Continuous`: `R = alpha*(op(A)^T op(T)^T op(T) + op(T)^T op(T) op(A)) + beta*R`
/// * `Discrete`:   `R = alpha*(op(A)^T op(T)^T op(T) op(A) - op(T)^T op(T)) + beta*R`
///
/// `T` is `uplo` triangular. With `hessenberg`, `A` is upper (`Upper`) or lower
/// (`Lower`) Hessenberg and entries beyond the first codiagonal are treated as
/// zero. On exit `a` holds `alpha*T^T T A` / `alpha*A T T^T` (continuous) or
/// `T A` / `A T` (discrete). `alpha == 0` reads neither `a` nor `t`.
pub fn mb01wd(
    dico: Dico,
    uplo: Uplo,
    trans: Trans,
    hessenberg: bool,
    alpha: f64,
    beta: f64,
    mut r: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    t: MatRef<'_, f64>,
) -> Result<()> {
    let n = r.nrows();
    if r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if a.nrows() != n || a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if t.nrows() != n || t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if n == 0 {
        return Ok(());
    }
    let part = if uplo == Uplo::Upper { Part::Upper } else { Part::Lower };
    if alpha == 0.0 {
        if beta == 0.0 {
            dlaset(part, 0.0, 0.0, r);
        } else if beta != 1.0 {
            dlascl(part, 1.0, beta, r)?;
        }
        return Ok(());
    }
    let (side, negtra) = match trans {
        Trans::Yes => (Side::Right, Trans::No),
        Trans::No => (Side::Left, Trans::Yes),
    };
    let reduc = hessenberg && n > 2;
    let tri = |tr: Trans, al: f64, a: MatMut<'_, f64>| -> Result<()> {
        if reduc {
            mb01zd(side, uplo, tr, Diag::NonUnit, 1, al, t, a)
        } else {
            dtrmm(side, uplo, tr, Diag::NonUnit, al, t, a);
            Ok(())
        }
    };
    tri(Trans::No, 1.0, a.as_mut())?;
    match dico {
        Dico::Continuous => {
            tri(Trans::Yes, alpha, a.as_mut())?;
            for j in 0..n {
                let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..n };
                for i in rows {
                    let old = if beta == 0.0 { 0.0 } else { beta * r[(i, j)] };
                    r[(i, j)] = a[(i, j)] + a[(j, i)] + old;
                }
            }
        }
        Dico::Discrete => {
            if reduc {
                mb01yd(uplo, negtra, 1, alpha, beta, a.as_ref(), r.as_mut())?;
            } else {
                dsyrk(uplo, negtra, alpha, a.as_ref(), beta, r.as_mut());
            }
            mb01yd(uplo, negtra, 0, -alpha, 1.0, t, r)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level3::triangle;
    use faer::{mat, Mat};

    fn check(dico: Dico, uplo: Uplo, trans: Trans, hess: bool) {
        let a0 = mat![[1.0, 2.0, 0.5, 1.0], [3.0, 1.0, 2.0, 0.0], [0.0, 4.0, 1.0, 2.0], [0.0, 0.0, 1.0, 3.0]];
        let a0 = if uplo == Uplo::Lower { a0.transpose().to_owned() } else { a0 };
        let tf = mat![[2.0, 1.0, 0.0, 1.0], [1.0, 3.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0], [2.0, 1.0, 3.0, 4.0]];
        let tt = triangle(uplo, Diag::NonUnit, tf.as_ref());
        let op = |m: &Mat<f64>| if trans == Trans::Yes { m.transpose().to_owned() } else { m.clone() };
        let (oa, ot) = (op(&a0), op(&tt));
        let r0 = Mat::from_fn(4, 4, |i, j| (i + j) as f64);
        let (alpha, beta) = (2.0, 0.5);
        let core: Mat<f64> = match dico {
            Dico::Continuous => oa.transpose() * ot.transpose() * &ot + ot.transpose() * &ot * &oa,
            Dico::Discrete => oa.transpose() * ot.transpose() * &ot * &oa - ot.transpose() * &ot,
        };
        let exp = Mat::from_fn(4, 4, |i, j| alpha * core[(i, j)] + beta * r0[(i, j)]);
        let (mut r, mut a) = (r0.clone(), a0.clone());
        mb01wd(dico, uplo, trans, hess, alpha, beta, r.as_mut(), a.as_mut(), tf.as_ref()).unwrap();
        for j in 0..4 {
            for i in 0..4 {
                if (uplo == Uplo::Upper) == (i <= j) || i == j {
                    assert!((r[(i, j)] - exp[(i, j)]).abs() < 1e-11, "{dico:?} {uplo:?} {trans:?} {hess} ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn all_modes() {
        for dico in [Dico::Continuous, Dico::Discrete] {
            for uplo in [Uplo::Upper, Uplo::Lower] {
                for trans in [Trans::No, Trans::Yes] {
                    for hess in [false, true] {
                        check(dico, uplo, trans, hess);
                    }
                }
            }
        }
    }
}
