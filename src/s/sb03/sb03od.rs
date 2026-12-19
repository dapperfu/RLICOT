//! SB03OD: Cholesky factor of the solution of a stable continuous- or
//! discrete-time Lyapunov equation, by Hammarling's method (SSS-SB03OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03md::Sb03mdFact;
use super::sb03ou::sb03ou;
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgerqf::dgerqf;
use crate::la::dlapy2::dlapy2;
use crate::la::level3::{dgemm, dtrmm};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Outputs of [`sb03od`].
#[derive(Debug, Clone, PartialEq)]
pub struct Sb03od {
    /// The N-by-N upper triangular Cholesky factor `U` (zero strict lower part).
    pub u: Mat<f64>,
    /// Scale factor `<= 1`.
    pub scale: f64,
    /// Eigenvalues of `A` (`NotFactored` with `min(N, M) > 0`, else empty).
    pub wr: Vec<f64>,
    pub wi: Vec<f64>,
    /// Fortran INFO = 1: `A` (nearly) singular or unstable; perturbed values were used.
    pub perturbed: bool,
}

/// SB03OD: compute `U` (upper triangular) with `X = op(U)'*op(U)` solving
/// `op(A)'*X + X*op(A) = -scale^2*op(B)'*op(B)` (`Dico::Continuous`) or
/// `op(A)'*X*op(A) - X = -scale^2*op(B)'*op(B)` (`Dico::Discrete`), where
/// `op(K) = K` for `trans = Trans::No` and `K'` for `Trans::Yes`. `b` is
/// M-by-N for `Trans::No` and N-by-M for `Trans::Yes`.
/// With `NotFactored`, `a` is overwritten by its Schur form `S` and `q` by
/// the Schur vectors; with `Factored`, they must hold them.
///
/// Errors (`Computation`): 2 `A` not stable (`NotFactored` only), 3 `S` not
/// stable (`Factored`), 4 `S` has a block that is not a standard 2-by-2,
/// 5 a 2-by-2 block with real eigenvalues, 6 DGEES failed.
///
/// Purpose: Lyapunov solver giving the solution in Cholesky-factored form.
/// Rationale: Same steps as the Fortran BLAS 3 path: DGEES and the stability
/// test, QR/RQ of `B` and its product with `Q`, SB03OU, `U*Q'` or `Q*U`,
/// a final QR/RQ and the sign fix of the diagonal.
/// Constraints: no workspace arguments; `b` is not modified (the Fortran
/// returns `U` in `B`).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03od(
    dico: Dico,
    fact: Sb03mdFact,
    trans: Trans,
    mut a: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<Sb03od> {
    let n = a.nrows();
    let cont = dico == Dico::Continuous;
    let ltrans = trans == Trans::Yes;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    let m = if ltrans { b.ncols() } else { b.nrows() };
    if (ltrans && b.nrows() != n) || (!ltrans && b.ncols() != n) {
        return Err(Error::IllegalArgument("B"));
    }
    let mn = m.min(n);
    let mut res = Sb03od { u: Mat::zeros(n, n), scale: 1.0, wr: vec![], wi: vec![], perturbed: false };
    if mn == 0 {
        return Ok(res);
    }
    if fact == Sb03mdFact::NotFactored {
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        if dgees(a.as_mut(), q.as_mut(), &mut wr, &mut wi).is_err() {
            return Err(Error::Computation { info: 6, reason: "DGEES failed" });
        }
        let emax = if cont {
            wr.iter().copied().fold(wr[0], f64::max)
        } else {
            (1..n).map(|j| dlapy2(wr[j], wi[j])).fold(dlapy2(wr[0], wi[0]), |e, t| if t > e { t } else { e })
        };
        if (cont && emax >= 0.0) || (!cont && emax >= 1.0) {
            return Err(Error::Computation { info: 2, reason: "A is not stable" });
        }
        res.wr = wr;
        res.wi = wi;
    }
    let q = q.as_ref();
    let mut b = b.to_owned();
    // Bbar: N-by-min(M,N) (ltrans) or min(M,N)-by-N.
    let mut bb;
    if ltrans {
        dgerqf(b.as_mut());
        bb = Mat::<f64>::from_fn(n, mn, |r, i| q[(n - mn + i, r)]);
        let rr = b.as_ref().submatrix(n - mn, m - mn, mn, mn);
        dtrmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, rr, bb.as_mut());
        if m < n {
            let z = b.as_ref().submatrix(0, 0, n - m, m);
            dgemm(Trans::Yes, Trans::No, 1.0, q.submatrix(0, 0, n - m, n), z, 1.0, bb.as_mut());
        }
    } else {
        dgeqrf(b.as_mut());
        bb = q.submatrix(0, 0, mn, n).to_owned();
        dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, b.as_ref().submatrix(0, 0, mn, mn), bb.as_mut());
        if m < n {
            let z = b.as_ref().submatrix(0, m, m, n - m);
            dgemm(Trans::No, Trans::No, 1.0, z, q.submatrix(m, 0, n - m, n), 1.0, bb.as_mut());
        }
    }
    let mut u = Mat::<f64>::zeros(n, n);
    let r = sb03ou(!cont, ltrans, a.as_ref(), bb.as_mut(), u.as_mut()).map_err(|e| match e {
        Error::Computation { info, reason } if info > 1 => Error::Computation { info: info + 1, reason },
        e => e,
    })?;
    res.scale = r.scale;
    res.perturbed = r.perturbed;
    // U := Q*U (ltrans) or U*Q'.
    let mut w = if ltrans { q.to_owned() } else { q.transpose().to_owned() };
    let side = if ltrans { Side::Right } else { Side::Left };
    dtrmm(side, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, u.as_ref(), w.as_mut());
    if ltrans {
        dgerqf(w.as_mut());
        for j in 0..n {
            if w[(j, j)] < 0.0 {
                for i in 0..=j {
                    w[(i, j)] = -w[(i, j)];
                }
            }
        }
    } else {
        dgeqrf(w.as_mut());
        let d: Vec<f64> = (0..n).map(|j| w[(j, j)]).collect();
        for j in 0..n {
            for i in 0..=j {
                if d[i] < 0.0 {
                    w[(i, j)] = -w[(i, j)];
                }
            }
        }
    }
    for j in 0..n {
        for i in j + 1..n {
            w[(i, j)] = 0.0;
        }
    }
    res.u = w;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn example() {
        let mut a = mat![[-1.0, 37.0, -12.0, -12.0], [-1.0, -10.0, 0.0, 4.0], [2.0, -4.0, 7.0, -6.0], [2.0, 2.0, 7.0, -9.0]];
        let b = mat![
            [1.0, 2.5, 1.0, 3.5],
            [0.0, 1.0, 0.0, 1.0],
            [-1.0, -2.5, -1.0, -1.5],
            [1.0, 2.5, 4.0, -5.5],
            [-1.0, -2.5, -4.0, 3.5]
        ];
        let mut q = Mat::<f64>::zeros(4, 4);
        let r = sb03od(Dico::Continuous, Sb03mdFact::NotFactored, Trans::No, a.as_mut(), q.as_mut(), b.as_ref()).unwrap();
        let ut = mat![[1.0, 0.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0], [2.0, -1.0, 1.0, 0.0], [-1.0, 1.0, -2.0, 1.0]];
        assert!((r.u.transpose() - &ut).norm_max() < 1e-10);
        assert_eq!(r.scale, 1.0);
    }
}
