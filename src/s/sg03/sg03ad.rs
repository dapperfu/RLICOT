//! SG03AD: generalized continuous or discrete Lyapunov equation with separation and error estimates (SSS-SG03AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgges::dgges;
use crate::la::dlacn2::dlacn2;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dnrm2::dnrm2;
use crate::m::mb01::mb01rd;
use crate::s::sg03::{sg03ax, sg03ay};
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// What SG03AD computes (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sg03adJob {
    /// 'X': the solution only.
    Solution,
    /// 'S': the separation only.
    Separation,
    /// 'B': the solution, the separation and the forward error bound.
    Both,
}

/// Result of [`sg03ad`].
#[derive(Debug, Clone)]
pub struct Sg03ad {
    /// Scale factor in (0, 1] set to avoid overflow in X (1 for `Separation`).
    pub scale: f64,
    /// Separation estimate (`Separation`, `Both`).
    pub sep: Option<f64>,
    /// Relative forward error estimate (`Both`).
    pub ferr: Option<f64>,
    /// Left orthogonal transformation Q (given or computed).
    pub q: Mat<f64>,
    /// Right orthogonal transformation Z (given or computed).
    pub z: Mat<f64>,
    /// Generalized eigenvalues `(alphar + i alphai) / beta`; empty when the
    /// pencil was given in factored form.
    pub alphar: Vec<f64>,
    /// See `alphar`.
    pub alphai: Vec<f64>,
    /// See `alphar`.
    pub beta: Vec<f64>,
    /// Fortran INFO = 3 (discrete) or 4 (continuous): the reduced equation
    /// was (nearly) singular and perturbed values were used.
    pub perturbed: bool,
}

/// SG03AD: solve `op(A)' X op(E) + op(E)' X op(A) = scale Y` (continuous) or
/// `op(A)' X op(A) - op(E)' X op(E) = scale Y` (discrete) for symmetric X,
/// with `op(M) = M` (`Trans::No`) or `M'` (`Trans::Yes`), and estimate the
/// separation and the relative forward error.
///
/// `factored = Some((q, z))` (FACT = 'F') means `a`, `e` already hold the
/// generalized Schur form `Q' A Z`, `Q' E Z`; otherwise (FACT = 'N') the
/// form is computed and `a`, `e` are overwritten by it. On entry `x` holds
/// the `uplo` triangle of Y (not referenced for `Separation`); on exit the
/// full solution X.
/// Errors: `Computation { info: 1 }` the factored A is not quasitriangular,
/// `info: 2` the QZ algorithm failed.
///
/// Purpose: Port of SLICOT SG03AD.
/// Rationale: Same steps as the Fortran: DGEGS (here [`dgges`] without
/// ordering, which computes the same decomposition), MB01RD transformations
/// (the BLAS 2 MB01RW branch for small workspace gives the same result),
/// SG03AX/SG03AY, and the DLACON (here [`dlacn2`]) separation estimate.
/// Constraints: for FACT = 'N' the Schur basis may differ from LAPACK's (no
/// balancing), so SEP/FERR are estimates that can differ in late digits.
/// Reference: Req: SSS-SG03AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sg03ad(
    dico: Dico,
    job: Sg03adJob,
    trans: Trans,
    uplo: Uplo,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    factored: Option<(MatRef<'_, f64>, MatRef<'_, f64>)>,
    mut x: MatMut<'_, f64>,
) -> Result<Sg03ad> {
    let n = a.nrows();
    let isdisc = dico == Dico::Discrete;
    let istran = trans == Trans::Yes;
    let wantx = job != Sg03adJob::Separation;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if let Some((q, z)) = factored {
        if q.nrows() != n || q.ncols() != n {
            return Err(Error::IllegalArgument("Q"));
        }
        if z.nrows() != n || z.ncols() != n {
            return Err(Error::IllegalArgument("Z"));
        }
    }
    if wantx && (x.nrows() != n || x.ncols() != n) {
        return Err(Error::IllegalArgument("X"));
    }
    let mut out = Sg03ad {
        scale: 1.0,
        sep: None,
        ferr: None,
        q: Mat::zeros(n, n),
        z: Mat::zeros(n, n),
        alphar: vec![],
        alphai: vec![],
        beta: vec![],
        perturbed: false,
    };
    if n == 0 {
        if job != Sg03adJob::Solution {
            out.sep = Some(0.0);
        }
        if job == Sg03adJob::Both {
            out.ferr = Some(0.0);
        }
        return Ok(out);
    }
    if let Some((q, z)) = factored {
        for i in 0..n.saturating_sub(2) {
            if a[(i + 1, i)] != 0.0 && a[(i + 2, i + 1)] != 0.0 {
                return Err(Error::Computation { info: 1, reason: "A is not upper quasitriangular" });
            }
        }
        out.q.copy_from(q);
        out.z.copy_from(z);
    } else {
        let g = dgges(a.as_mut(), e.as_mut())
            .map_err(|_| Error::Computation { info: 2, reason: "the QZ algorithm failed" })?;
        out.q = g.q;
        out.z = g.z;
        out.alphar = g.alphar;
        out.alphai = g.alphai;
        out.beta = g.beta;
    }
    let (a, e) = (a.as_ref(), e.as_ref());
    // Reduced Lyapunov solver; returns (scale, perturbed).
    let solve = |t: Trans, y: MatMut<'_, f64>| -> Result<(f64, bool)> {
        if isdisc {
            sg03ax(t, a, e, y).map(|r| (r.scale, r.perturbed))
        } else {
            sg03ay(t, a, e, y).map(|r| (r.scale, r.perturbed))
        }
    };

    if wantx {
        let (left, right) = if istran { (&out.q, &out.z) } else { (&out.z, &out.q) };
        let y = x.to_owned();
        mb01rd(uplo, Trans::Yes, 0.0, 1.0, x.as_mut(), left.as_ref(), y.as_ref())?;
        if uplo == Uplo::Lower {
            for j in 0..n {
                for i in j + 1..n {
                    x[(j, i)] = x[(i, j)];
                }
            }
        }
        let (s, p) = solve(trans, x.as_mut())?;
        out.scale = s;
        out.perturbed |= p;
        let y = x.to_owned();
        mb01rd(Uplo::Upper, Trans::No, 0.0, 1.0, x.as_mut(), right.as_ref(), y.as_ref())?;
        for j in 0..n {
            for i in j + 1..n {
                x[(i, j)] = x[(j, i)];
            }
        }
    }

    if job != Sg03adJob::Solution {
        let mut scale1 = 1.0;
        let mut res: Result<()> = Ok(());
        let est = dlacn2(n * n, |v, transpose| {
            let t = if transpose == istran { Trans::No } else { Trans::Yes };
            let mut w = Mat::from_fn(n, n, |i, j| v[i + j * n]);
            match solve(t, w.as_mut()) {
                Ok((s, p)) => {
                    scale1 = s;
                    out.perturbed |= p;
                }
                Err(er) => res = Err(er),
            }
            for j in 0..n {
                for i in 0..n {
                    v[i + j * n] = w[(i, j)];
                }
            }
        });
        res?;
        let sep = scale1 / est;
        out.sep = Some(sep);
        if job == Sg03adJob::Both {
            let eps = dlamch(Mach::Precision);
            let ca = faer::Col::<f64>::from_fn(n, |i| dnrm2(a.col(i).subrows(0, (i + 2).min(n))));
            let ce = faer::Col::<f64>::from_fn(n, |i| dnrm2(e.col(i).subrows(0, i + 1)));
            let (norma, norme) = (dnrm2(ca.as_ref()), dnrm2(ce.as_ref()));
            out.ferr = Some(if isdisc {
                (norma * norma + norme * norme) * eps / sep
            } else {
                2.0 * norma * norme * eps / sep
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residual_both_dicos() {
        let a0 = mat![[3.0, 1.0, 1.0], [1.0, 3.0, 0.0], [1.0, 0.0, 2.0]];
        let e0 = mat![[1.0, 3.0, 0.0], [3.0, 2.0, 1.0], [1.0, 0.0, 1.0]];
        let y = mat![[-64.0, -73.0, -28.0], [-73.0, -70.0, -25.0], [-28.0, -25.0, -18.0]];
        for dico in [Dico::Continuous, Dico::Discrete] {
            for t in [Trans::No, Trans::Yes] {
                let (mut a, mut e, mut x) = (a0.clone(), e0.clone(), y.clone());
                let r = sg03ad(dico, Sg03adJob::Both, t, Uplo::Upper, a.as_mut(), e.as_mut(), None, x.as_mut())
                    .unwrap();
                let (oa, oe) = if t == Trans::No { (a0.clone(), e0.clone()) } else { (a0.transpose().to_owned(), e0.transpose().to_owned()) };
                let res = if dico == Dico::Continuous {
                    oa.transpose() * &x * &oe + oe.transpose() * &x * &oa - &y * r.scale
                } else {
                    oa.transpose() * &x * &oa - oe.transpose() * &x * &oe - &y * r.scale
                };
                assert!(res.norm_max() < 1e-10, "{dico:?} {t:?}");
                assert!(r.sep.unwrap() > 0.0 && r.ferr.unwrap() > 0.0);
            }
        }
    }
}
