//! SB04PD: solve the continuous- or discrete-time Sylvester equation
//! `op(A)X + isgn X op(B) = scale C` or `op(A)X op(B) + isgn X = scale C`
//! by the Bartels-Stewart method (SSS-SB04PD).
//! Reference: Req: SSS-SB04PD, plans/20261218_173616_complete-slicot-port.md

use super::sb04py::sb04py;
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dtrsyl::dtrsyl;
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

/// How A (or B) is supplied (Fortran FACTA / FACTB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb04pdFact {
    /// 'N': general matrix; its Schur factorization is computed.
    NotFactored,
    /// 'F': already in real Schur form, with the Schur vectors given.
    Factored,
    /// 'S': upper quasi-triangular; no Schur vectors are used.
    Schur,
}

/// Scale factor and warning of [`sb04pd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb04pdResult {
    /// Scale factor `<= 1` set to avoid overflow in X.
    pub scale: f64,
    /// Fortran INFO = M+N+1: A and -isgn*B (or their reciprocals) have
    /// common or close eigenvalues and perturbed values were used (warning).
    pub perturbed: bool,
}

/// Reverse rows and columns of the transpose: `P T' P` keeps a real Schur
/// matrix upper quasi-triangular with the same standardized 2x2 blocks.
fn flip_t(t: MatRef<'_, f64>) -> Mat<f64> {
    let n = t.nrows();
    Mat::from_fn(n, n, |i, j| t[(n - 1 - j, n - 1 - i)])
}

/// DTRSYL for any TRANA/TRANB through the no-transpose solver:
/// `A' = P Â P` with `Â = flip_t(A)`, so `A'X = P Â (P X)` (and likewise for B).
fn dtrsyl_op(trana: Trans, tranb: Trans, isgn: i32, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> (f64, bool) {
    let (m, n) = (a.nrows(), b.nrows());
    let fa = trana == Trans::Yes;
    let fb = tranb == Trans::Yes;
    let aa = if fa { flip_t(a) } else { a.to_owned() };
    let bb = if fb { flip_t(b) } else { b.to_owned() };
    let ri = |i: usize| if fa { m - 1 - i } else { i };
    let rj = |j: usize| if fb { n - 1 - j } else { j };
    let mut y = Mat::from_fn(m, n, |i, j| c[(ri(i), rj(j))]);
    let r = dtrsyl(isgn, aa.as_ref(), bb.as_ref(), y.as_mut());
    for i in 0..m {
        for j in 0..n {
            c[(ri(i), rj(j))] = y[(i, j)];
        }
    }
    (r.scale, r.perturbed)
}

/// SB04PD: solve for X (`m x n`, overwriting `c`)
/// `op(A) X + isgn X op(B) = scale C` (`Dico::Continuous`) or
/// `op(A) X op(B) + isgn X = scale C` (`Dico::Discrete`), `isgn = ±1`.
/// For `Sb04pdFact::NotFactored`, `a` is overwritten by its Schur form and
/// `u` (`m x m`) receives the Schur vectors; for `Factored`, `a` is in Schur
/// form and `u` holds the vectors; for `Schur`, `u` is not referenced (any
/// shape). The same holds for `b`, `v` (`n x n`) and `factb`.
///
/// Errors: `Error::Computation` with INFO = i (QR failure for A) or
/// INFO = m + i (QR failure for B). Close eigenvalues are a warning
/// (`perturbed`), as in the Fortran INFO = M+N+1.
/// Purpose: Bartels-Stewart Sylvester solver.
/// Rationale: same steps as the Fortran (DGEES, U'CV, DTRSYL or SB04PY, UXV');
/// the transposed DTRSYL cases are mapped onto the no-transpose solver by a
/// row/column reversal, which is exact in exact arithmetic.
/// Reference: Req: SSS-SB04PD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb04pd(
    dico: Dico,
    facta: Sb04pdFact,
    factb: Sb04pdFact,
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    mut a: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Sb04pdResult> {
    let (m, n) = (a.nrows(), b.nrows());
    if isgn != 1 && isgn != -1 {
        return Err(Error::IllegalArgument("ISGN"));
    }
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if facta != Sb04pdFact::Schur && (u.nrows() != m || u.ncols() != m) {
        return Err(Error::IllegalArgument("U"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if factb != Sb04pdFact::Schur && (v.nrows() != n || v.ncols() != n) {
        return Err(Error::IllegalArgument("V"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut res = Sb04pdResult { scale: 1.0, perturbed: false };
    if m == 0 || n == 0 {
        return Ok(res);
    }
    if facta == Sb04pdFact::NotFactored {
        let (mut wr, mut wi) = (vec![0.0; m], vec![0.0; m]);
        dgees(a.as_mut(), u.as_mut(), &mut wr, &mut wi)?;
    }
    if facta != Sb04pdFact::Schur {
        let t = u.as_ref().transpose() * c.as_ref();
        c.copy_from(&t);
    }
    if factb == Sb04pdFact::NotFactored {
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        dgees(b.as_mut(), v.as_mut(), &mut wr, &mut wi).map_err(|e| match e {
            Error::Computation { info, reason } => Error::Computation { info: info + m as i32, reason },
            e => e,
        })?;
    }
    if factb != Sb04pdFact::Schur {
        let t = c.as_ref() * v.as_ref();
        c.copy_from(&t);
    }
    let (scale, perturbed) = match dico {
        Dico::Continuous => dtrsyl_op(trana, tranb, isgn, a.as_ref(), b.as_ref(), c.as_mut()),
        Dico::Discrete => {
            let r = sb04py(trana, tranb, isgn, a.as_ref(), b.as_ref(), c.as_mut())?;
            (r.scale, r.perturbed)
        }
    };
    res.scale = scale;
    res.perturbed = perturbed;
    if facta != Sb04pdFact::Schur {
        let t = u.as_ref() * c.as_ref();
        c.copy_from(&t);
    }
    if factb != Sb04pdFact::Schur {
        let t = c.as_ref() * v.as_ref().transpose();
        c.copy_from(&t);
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn all_variants() {
        let a0 = mat![[2.0, 1.0, 3.0], [0.0, 2.0, 1.0], [6.0, 1.0, 2.0]];
        let b0 = mat![[2.0, 1.0], [1.0, 6.0]];
        let x = Mat::from_fn(3, 2, |i, j| 1.0 + i as f64 - 0.7 * j as f64);
        for dico in [Dico::Continuous, Dico::Discrete] {
            for ta in [Trans::No, Trans::Yes] {
                for tb in [Trans::No, Trans::Yes] {
                    for isgn in [1, -1] {
                        let oa = if ta == Trans::Yes { a0.transpose().to_owned() } else { a0.clone() };
                        let ob = if tb == Trans::Yes { b0.transpose().to_owned() } else { b0.clone() };
                        let (p1, p2) = match dico {
                            Dico::Continuous => (&oa * &x, &x * &ob),
                            Dico::Discrete => (&oa * &x * &ob, x.clone()),
                        };
                        let mut c = Mat::from_fn(3, 2, |i, j| p1[(i, j)] + isgn as f64 * p2[(i, j)]);
                        let (mut a, mut b) = (a0.clone(), b0.clone());
                        let (mut u, mut v) = (Mat::zeros(3, 3), Mat::zeros(2, 2));
                        let f = Sb04pdFact::NotFactored;
                        let r = sb04pd(dico, f, f, ta, tb, isgn, a.as_mut(), u.as_mut(), b.as_mut(), v.as_mut(), c.as_mut())
                            .unwrap();
                        for i in 0..3 {
                            for j in 0..2 {
                                assert!((c[(i, j)] - r.scale * x[(i, j)]).abs() < 1e-10, "{dico:?} {ta:?} {tb:?} {isgn}");
                            }
                        }
                    }
                }
            }
        }
    }
}
