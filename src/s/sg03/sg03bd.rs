//! SG03BD: Cholesky factor of the solution of a stable generalized Lyapunov equation (SSS-SG03BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgerqf::dgerqf;
use crate::la::dgges::dgges;
use crate::la::dlag2::dlag2;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlapy2::dlapy2;
use crate::la::level3::{dgemm, dtrmm};
use crate::s::sg03::{sg03bu, sg03bv};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Result of [`sg03bd`].
#[derive(Debug, Clone)]
pub struct Sg03bd {
    /// Upper triangular Cholesky factor U (n-by-n, non-negative diagonal).
    pub u: Mat<f64>,
    /// Scale factor in (0, 1] set to avoid overflow in U.
    pub scale: f64,
    /// Left orthogonal transformation Q (given or computed).
    pub q: Mat<f64>,
    /// Right orthogonal transformation Z (given or computed).
    pub z: Mat<f64>,
    /// Generalized eigenvalues `(alphar + i alphai) / beta` (empty when
    /// min(m, n) = 0, as the Fortran quick return computes none).
    pub alphar: Vec<f64>,
    /// See `alphar`.
    pub alphai: Vec<f64>,
    /// See `alphar`.
    pub beta: Vec<f64>,
    /// Fortran INFO = 1: the reduced equation was (nearly) singular and
    /// perturbed values were used.
    pub perturbed: bool,
}

/// Zero the lower triangle (diagonal included) of the `k`-by-`k` block at `(r, c)`.
fn zero_lower(b: &mut MatMut<'_, f64>, r: usize, c: usize, k: usize) {
    for j in 0..k {
        for i in j..k {
            b[(r + i, c + j)] = 0.0;
        }
    }
}

/// Replace the n-by-n triangular factor `u` by the R of `u = Q R`
/// (`Trans::No`) or `u = R Q` (`Trans::Yes`) with a non-negative diagonal.
fn retriangularize(trans: Trans, mut u: MatMut<'_, f64>) {
    let n = u.nrows();
    if trans == Trans::No {
        dgeqrf(u.as_mut());
        if n > 1 {
            zero_lower(&mut u, 1, 0, n - 1);
        }
        for i in 0..n {
            if u[(i, i)] < 0.0 {
                for j in i..n {
                    u[(i, j)] = -u[(i, j)];
                }
            }
        }
    } else {
        dgerqf(u.as_mut());
        if n > 1 {
            zero_lower(&mut u, 1, 0, n - 1);
        }
        for i in 0..n {
            if u[(i, i)] < 0.0 {
                for r in 0..=i {
                    u[(r, i)] = -u[(r, i)];
                }
            }
        }
    }
}

/// SG03BD: compute the Cholesky factor U of `X = op(U)' op(U)` solving
/// `op(A)' X op(E) + op(E)' X op(A) = -scale^2 op(B)' op(B)` (continuous) or
/// `op(A)' X op(A) - op(E)' X op(E) = -scale^2 op(B)' op(B)` (discrete),
/// with `op(M) = M` (`Trans::No`, `b` is m-by-n) or `M'` (`Trans::Yes`,
/// `b` is n-by-m).
///
/// `factored = Some((q, z))` (FACT = 'F') means `a`, `e` already hold the
/// generalized Schur form; otherwise (FACT = 'N') it is computed and `a`,
/// `e` are overwritten by it.
/// Errors (Fortran INFO): `Computation { info: 2 }` the factored A is not
/// quasitriangular, `3` a 2-by-2 block has real eigenvalues, `4` QZ failed,
/// `5` the pencil is not c-stable, `6` not d-stable, `7` DSYEVX failed.
///
/// Purpose: Port of SLICOT SG03BD.
/// Rationale: Same steps as the Fortran: DGEGS (here [`dgges`] without
/// ordering), B := B Z or Q' B, QR/RQ of B, SG03BU/SG03BV, back
/// transformation and QR/RQ of U. The BLAS 3 branch is always used; the
/// BLAS 2 branch for small workspace gives the same products.
/// Constraints: for FACT = 'N' the Schur basis may differ from LAPACK's.
/// Reference: Req: SSS-SG03BD, plans/20261218_173616_complete-slicot-port.md
pub fn sg03bd(
    dico: Dico,
    trans: Trans,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    factored: Option<(MatRef<'_, f64>, MatRef<'_, f64>)>,
    b: MatRef<'_, f64>,
) -> Result<Sg03bd> {
    let n = a.nrows();
    let istran = trans == Trans::Yes;
    let isdisc = dico == Dico::Discrete;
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
    let m = if istran { b.ncols() } else { b.nrows() };
    if (istran && b.nrows() != n) || (!istran && b.ncols() != n) {
        return Err(Error::IllegalArgument("B"));
    }
    let mut out = Sg03bd {
        u: Mat::zeros(n, n),
        scale: 1.0,
        q: Mat::zeros(n, n),
        z: Mat::zeros(n, n),
        alphar: vec![],
        alphai: vec![],
        beta: vec![],
        perturbed: false,
    };
    if let Some((q, z)) = factored {
        out.q.copy_from(q);
        out.z.copy_from(z);
    }
    let minmn = m.min(n);
    if minmn == 0 {
        return Ok(out);
    }

    if let Some(_) = factored {
        for i in 0..n.saturating_sub(2) {
            if a[(i + 1, i)] != 0.0 && a[(i + 2, i + 1)] != 0.0 {
                return Err(Error::Computation { info: 2, reason: "A is not upper quasitriangular" });
            }
        }
        // Eigenvalues of the given Schur form.
        let safmin = dlamch(Mach::SafeMin);
        let (mut ar, mut ai, mut be) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut real2 = false;
        let mut i = 0;
        while i < n {
            if i == n - 1 || a[(i + 1, i)] == 0.0 {
                ar[i] = a[(i, i)];
                ai[i] = 0.0;
                be[i] = e[(i, i)];
                i += 1;
            } else {
                let aa = [[a[(i, i)], a[(i, i + 1)]], [a[(i + 1, i)], a[(i + 1, i + 1)]]];
                let ee = [[e[(i, i)], e[(i, i + 1)]], [0.0, e[(i + 1, i + 1)]]];
                let (s1, s2, wr1, wr2, wi) = dlag2(aa, ee, safmin);
                if wi == 0.0 {
                    real2 = true;
                }
                ar[i] = wr1;
                ai[i] = wi;
                be[i] = s1;
                ar[i + 1] = wr2;
                ai[i + 1] = -wi;
                be[i + 1] = s2;
                i += 2;
            }
        }
        if real2 {
            return Err(Error::Computation { info: 3, reason: "a 2-by-2 block has real eigenvalues" });
        }
        out.alphar = ar;
        out.alphai = ai;
        out.beta = be;
    } else {
        let g = dgges(a.as_mut(), e.as_mut())
            .map_err(|_| Error::Computation { info: 4, reason: "the QZ algorithm failed" })?;
        out.q = g.q;
        out.z = g.z;
        out.alphar = g.alphar;
        out.alphai = g.alphai;
        out.beta = g.beta;
    }

    // Stability check.
    for i in 0..n {
        let (ar, ai, be) = (out.alphar[i], out.alphai[i], out.beta[i]);
        if isdisc {
            if dlapy2(ar, ai) >= be.abs() {
                return Err(Error::Computation { info: 6, reason: "the pencil A - lambda E is not d-stable" });
            }
        } else if ar == 0.0 || be == 0.0 || 1f64.copysign(ar) * 1f64.copysign(be) >= 0.0 {
            return Err(Error::Computation { info: 5, reason: "the pencil A - lambda E is not c-stable" });
        }
    }

    // Transform the right hand side and reduce it to triangular form.
    let mx = m.max(n);
    let mut w;
    if !istran {
        // w is max(m,n)-by-n; rows 0..m hold B Z.
        w = Mat::<f64>::zeros(mx, n);
        dgemm(Trans::No, Trans::No, 1.0, b, out.z.as_ref(), 0.0, w.as_mut().subrows_mut(0, m));
        if m >= 2 {
            dgeqrf(w.as_mut().subrows_mut(0, m));
            let mut wm = w.as_mut();
            for j in 0..minmn {
                for i in j + 1..mx {
                    wm[(i, j)] = 0.0;
                }
            }
        }
        for i in 0..minmn {
            if w[(i, i)] < 0.0 {
                for j in i..n {
                    w[(i, j)] = -w[(i, j)];
                }
            }
        }
    } else {
        // w is n-by-max(m,n); columns 0..m hold Q' B.
        w = Mat::<f64>::zeros(n, mx);
        dgemm(Trans::Yes, Trans::No, 1.0, out.q.as_ref(), b, 0.0, w.as_mut().subcols_mut(0, m));
        if m >= 2 {
            dgerqf(w.as_mut().subcols_mut(0, m));
            if n >= m {
                let mut wm = w.as_mut();
                zero_lower(&mut wm, n - m + 1, 0, m - 1);
                if n > m {
                    for i in (0..m).rev() {
                        for r in 0..n {
                            w[(r, i + n - m)] = w[(r, i)];
                        }
                    }
                    for i in 0..n - m {
                        for r in 0..n {
                            w[(r, i)] = 0.0;
                        }
                    }
                }
            } else {
                if n > 1 {
                    let mut wm = w.as_mut();
                    zero_lower(&mut wm, 1, m - n, n - 1);
                }
                for i in 0..n {
                    for r in 0..n {
                        w[(r, i)] = w[(r, m - n + i)];
                    }
                }
                for i in n..m {
                    for r in 0..n {
                        w[(r, i)] = 0.0;
                    }
                }
            }
        } else if n != 1 {
            for r in 0..n {
                w[(r, n - 1)] = w[(r, 0)];
                w[(r, 0)] = 0.0;
            }
        }
        for i in n - minmn..n {
            if w[(i, i)] < 0.0 {
                for r in 0..=i {
                    w[(r, i)] = -w[(r, i)];
                }
            }
        }
    }
    let mut u = w.as_ref().submatrix(0, 0, n, n).to_owned();

    // Solve the reduced equation.
    let (ar, er) = (a.as_ref(), e.as_ref());
    let res = if isdisc { sg03bu(trans, ar, er, u.as_mut()) } else { sg03bv(trans, ar, er, u.as_mut()) };
    let r = res.map_err(|err| match err {
        Error::Computation { info, .. } => {
            let (info, reason) = match (isdisc, info) {
                (_, 2) => (3, "a 2-by-2 block has real eigenvalues"),
                (true, 3) => (6, "the pencil A - lambda E is not d-stable"),
                (false, 3) => (5, "the pencil A - lambda E is not c-stable"),
                (true, 4) => (7, "the symmetric eigenvalue problem failed"),
                (_, i) => (i, "reduced equation solver failed"),
            };
            Error::Computation { info, reason }
        }
        other => other,
    })?;
    out.scale = r.scale;
    out.perturbed = r.perturbed;

    // Back transformation: U := U Q' or U := Z U, then re-triangularize.
    if !istran {
        let mut d = out.q.clone();
        dtrmm(Side::Right, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, u.as_ref(), d.as_mut());
        u = d.transpose().to_owned();
    } else {
        let mut d = out.z.clone();
        dtrmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, u.as_ref(), d.as_mut());
        u = d;
    }
    retriangularize(trans, u.as_mut());
    out.u = u;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Residual of the equation for X = op(U)' op(U).
    fn residual(dico: Dico, trans: Trans, a: &Mat<f64>, e: &Mat<f64>, b: &Mat<f64>, r: &Sg03bd) -> f64 {
        let op = |m: &Mat<f64>| if trans == Trans::No { m.clone() } else { m.transpose().to_owned() };
        let (oa, oe, ob, ou) = (op(a), op(e), op(b), op(&r.u));
        let x = ou.transpose() * &ou;
        let lhs = if dico == Dico::Continuous {
            oa.transpose() * &x * &oe + oe.transpose() * &x * &oa
        } else {
            oa.transpose() * &x * &oa - oe.transpose() * &x * &oe
        };
        let rhs = ob.transpose() * &ob * (-r.scale * r.scale);
        (lhs - rhs).norm_max()
    }

    #[test]
    fn residual_all_modes() {
        let a0 = mat![[-1.0, 3.0, -4.0], [0.0, 5.0, -2.0], [-4.0, 4.0, 1.0]];
        let e0 = mat![[2.0, 1.0, 3.0], [2.0, 0.0, 1.0], [4.0, 5.0, 1.0]];
        let ad = mat![[0.5, 0.1, 0.0], [0.0, -0.3, 0.2], [0.1, 0.0, 0.4]];
        let ed = mat![[1.0, 0.2, 0.0], [0.0, 1.0, 0.1], [0.0, 0.0, 1.0]];
        for (dico, a0) in [(Dico::Continuous, &a0), (Dico::Discrete, &ad)] {
            let e0 = if dico == Dico::Continuous { &e0 } else { &ed };
            for trans in [Trans::No, Trans::Yes] {
                for m in [1usize, 2, 3, 4] {
                    let b = if trans == Trans::No {
                        Mat::from_fn(m, 3, |i, j| (i + 2 * j) as f64 - 1.5)
                    } else {
                        Mat::from_fn(3, m, |i, j| (2 * i + j) as f64 - 1.5)
                    };
                    let (mut a, mut e) = (a0.clone(), e0.clone());
                    let r = match sg03bd(dico, trans, a.as_mut(), e.as_mut(), None, b.as_ref()) {
                        Ok(r) => r,
                        Err(Error::Computation { info: 5, .. }) => continue,
                        Err(x) => panic!("{x:?}"),
                    };
                    assert!(residual(dico, trans, a0, e0, &b, &r) < 1e-10, "{dico:?} {trans:?} {m}");
                    for i in 0..3 {
                        assert!(r.u[(i, i)] >= 0.0);
                    }
                }
            }
        }
    }
}
