//! SB02OD: continuous- or discrete-time algebraic Riccati equation by the
//! generalized Schur method (SSS-SB02OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgees::dgees;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dgges::dgges;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::dtgsen::dtgsen;
use crate::la::dtrsen::dtrsen;
use crate::s::sb02::{sb02mr, sb02mv, sb02ou, sb02ov, sb02ow, sb02oy, Fact, Jobb, ProblemType};
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatRef};

/// Which eigenvalues lead the ordered Schur form (Fortran SORT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    /// 'S': stable eigenvalues first.
    Stable,
    /// 'U': unstable eigenvalues first.
    Unstable,
}

/// Result of SB02OD.
#[derive(Debug, Clone)]
pub struct Sb02od {
    /// The symmetric solution X (n-by-n).
    pub x: Mat<f64>,
    /// Reciprocal condition number of U1 (RCOND).
    pub rcond: f64,
    /// Real parts of the 2n generalized eigenvalue numerators (ALFAR).
    pub alfar: Vec<f64>,
    /// Imaginary parts (ALFAI).
    pub alfai: Vec<f64>,
    /// Denominators (BETA); all ones for continuous time with `Jobb::G`.
    pub beta: Vec<f64>,
    /// The ordered (quasi-)triangular matrix S (2n-by-2n), with S(2,1) = 0.
    pub s: Mat<f64>,
    /// The ordered upper triangular T (2n-by-2n); `None` for continuous time with `Jobb::G`.
    pub t: Option<Mat<f64>>,
    /// The right transformation matrix U (2n-by-2n).
    pub u: Mat<f64>,
    /// `Jobb::B`: reciprocal condition number of the compressing factor (DWORK(2)).
    pub rcondl: Option<f64>,
    /// Scaling factor used for the solution (DWORK(3)); X was multiplied by it back.
    pub scale: f64,
}

fn err(info: i32, reason: &'static str) -> Error {
    Error::Computation { info, reason }
}

/// Purpose: solve the Riccati equation (optimal control form of SB02OY) for
/// X = U2 inv(U1) from the stable deflating subspace of the extended pencil.
/// Rationale: as the Fortran: data scaling, SB02OY compression, ordered QZ
/// (DGGES + DTGSEN) or, for continuous time with `Jobb::G`, ordered Schur
/// (DGEES + DTRSEN), then the LU solve of `U1' X = U2'` and symmetrization.
/// Assumptions: `b` is B (n-by-m) for `Jobb::B`, else the `uplo` triangle of G;
/// `q` is the `uplo` triangle of Q or C (p-by-n) per `fact`; `r` is the `uplo`
/// triangle of R or D (p-by-m), required for `Jobb::B`; `l` is `None` for L = 0.
/// Constraints: DGGES balancing is omitted, so S, T, U may differ from LAPACK
/// by the choice of Schur basis; X and the eigenvalues do not. Errors
/// (Fortran INFO): 1 singular pencil, 2 QZ/QR failure, 3 reordering failure,
/// 4 roundoff changed the ordering, 5 wrong number of stable eigenvalues,
/// 6 U1 singular.
/// Reference: Req: SSS-SB02OD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb02od(
    dico: Dico,
    jobb: Jobb,
    fact: Fact,
    uplo: Uplo,
    sort: Sort,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: Option<MatRef<'_, f64>>,
    l: Option<MatRef<'_, f64>>,
    tol: f64,
) -> Result<Sb02od> {
    let n = a.nrows();
    let nn = 2 * n;
    let discr = dico == Dico::Discrete;
    let ljobb = jobb == Jobb::B;
    let lsort = sort == Sort::Stable;
    let lfacn = fact == Fact::None;
    let lfacq = fact == Fact::C;
    let lfacr = fact == Fact::D;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if n == 0 {
        return Ok(Sb02od {
            x: Mat::zeros(0, 0),
            rcond: 1.0,
            alfar: vec![],
            alfai: vec![],
            beta: vec![],
            s: Mat::zeros(0, 0),
            t: None,
            u: Mat::zeros(0, 0),
            rcondl: None,
            scale: 1.0,
        });
    }
    let symq = lfacn || lfacr;
    let mut scale = 1.0;
    let (mut qs, mut rs, mut ls) = (q.to_owned(), r.map(|r| r.to_owned()), l.map(|l| l.to_owned()));
    if ljobb {
        let rr = r.ok_or(Error::IllegalArgument("R"))?;
        scale = if symq { dlansy(Norm::One, uplo, q) } else { dlange(Norm::One, q) };
        let symr = lfacn || lfacq;
        scale += if symr { dlansy(Norm::One, uplo, rr) } else { dlange(Norm::One, rr) };
        if let Some(l) = l {
            scale += dlange(Norm::One, l);
        }
        if scale == 0.0 {
            scale = 1.0;
        }
        let qscal = if symq { scale } else { scale.sqrt() };
        let rscal = if symr { scale } else { scale.sqrt() };
        qs = &qs * (1.0 / qscal);
        rs = rs.map(|m| &m * (1.0 / rscal));
        ls = ls.map(|m| &m * (1.0 / scale));
    }
    let oy = sb02oy(ProblemType::Optimal, dico, jobb, fact, uplo, a, b, qs.as_ref(), rs.as_ref().map(|m| m.as_ref()), ls.as_ref().map(|m| m.as_ref()), None, tol)?;
    let mut s = oy.af;
    let mut t = oy.bf;
    let rcondl = if ljobb { oy.rcond } else { None };
    let mut lscl = false;
    let mut rnorm = 1.0;
    if !ljobb {
        scale = if symq { dlansy(Norm::One, uplo, q).sqrt() } else { dlange(Norm::One, q) };
        rnorm = dlansy(Norm::One, uplo, b).sqrt();
        lscl = scale.min(rnorm) > 0.0 && scale != rnorm;
        let mul = |r0: usize, c0: usize, nr: usize, nc: usize, f: f64, m: &mut Mat<f64>| {
            for j in c0..c0 + nc {
                for i in r0..r0 + nr {
                    m[(i, j)] *= f;
                }
            }
        };
        if lscl {
            if discr {
                mul(n, 0, n, n, rnorm / scale, &mut s);
                if let Some(t) = t.as_mut() {
                    mul(0, n, n, n, scale / rnorm, t);
                }
            } else {
                mul(n, 0, n, n, -rnorm / scale, &mut s);
                mul(0, n, n, n, scale / rnorm, &mut s);
                mul(n, n, n, n, -1.0, &mut s);
            }
        } else if !discr {
            mul(n, 0, n, nn, -1.0, &mut s);
        }
    }

    // Ordered Schur decomposition; U holds the right (Schur) vectors.
    let reord = |e: Error| match e {
        Error::Computation { .. } => err(3, "reordering of the Schur form failed"),
        e => e,
    };
    let (u, alfar, alfai, beta, ndim);
    if discr || ljobb {
        let mut t_ = t.take().ok_or(err(1, "pencil matrix B_f missing"))?;
        let swap = discr && lsort;
        let (p1, p2) = if swap { (&mut t_, &mut s) } else { (&mut s, &mut t_) };
        let mut g = dgges(p1.as_mut(), p2.as_mut()).map_err(|_| err(2, "QZ algorithm failed"))?;
        let sel = |ar: f64, ai: f64, be: f64| {
            if discr {
                sb02ov(ar, ai, be)
            } else if lsort {
                sb02ow(ar, ai, be)
            } else {
                sb02ou(ar, ai, be)
            }
        };
        let select: Vec<bool> = (0..nn).map(|i| sel(g.alphar[i], g.alphai[i], g.beta[i])).collect();
        let res = dtgsen(&select, p1.as_mut(), p2.as_mut(), g.q.as_mut(), g.z.as_mut()).map_err(reord)?;
        let still = (0..nn).filter(|&i| sel(res.alphar[i], res.alphai[i], res.beta[i])).count();
        if (0..res.m).any(|i| !sel(res.alphar[i], res.alphai[i], res.beta[i])) || still != res.m {
            return Err(err(4, "roundoff changed the eigenvalue ordering"));
        }
        let (mut ar, mut ai, mut be) = (res.alphar, res.alphai, res.beta);
        if swap {
            for i in 0..n {
                ar.swap(i, n + i);
                ai.swap(i, n + i);
                be.swap(i, n + i);
            }
        }
        t = Some(t_);
        u = g.z;
        alfar = ar;
        alfai = ai;
        beta = be;
        ndim = res.m;
    } else {
        let mut uu = Mat::<f64>::zeros(nn, nn);
        let (mut wr, mut wi) = (vec![0.0; nn], vec![0.0; nn]);
        dgees(s.as_mut(), uu.as_mut(), &mut wr, &mut wi).map_err(|_| err(2, "QR algorithm failed"))?;
        let sel = |re: f64, im: f64| if lsort { sb02mv(re, im) } else { sb02mr(re, im) };
        let select: Vec<bool> = (0..nn).map(|i| sel(wr[i], wi[i])).collect();
        let (mut wr2, mut wi2) = (vec![0.0; nn], vec![0.0; nn]);
        let m = dtrsen(s.as_mut(), Some(uu.as_mut()), &select, &mut wr2, &mut wi2).map_err(reord)?;
        let still = (0..nn).filter(|&i| sel(wr2[i], wi2[i])).count();
        if (0..m).any(|i| !sel(wr2[i], wi2[i])) || still != m {
            return Err(err(4, "roundoff changed the eigenvalue ordering"));
        }
        u = uu;
        alfar = wr2;
        alfai = wi2;
        beta = vec![1.0; nn];
        ndim = m;
    }
    if ndim != n {
        return Err(err(5, "the number of stable eigenvalues is not n"));
    }

    // Solve U1' X = U2'.
    let mut x = Mat::from_fn(n, n, |i, j| u[(n + j, i)]);
    let mut u1 = u.as_ref().submatrix(0, 0, n, n).to_owned();
    let unorm = dlange(Norm::One, u1.as_ref());
    let (ipiv, sing) = dgetrf(u1.as_mut());
    if sing.is_some() {
        return Err(err(6, "U1 is singular"));
    }
    let rcond = dgecon(Norm::One, u1.as_ref(), unorm);
    if rcond < EPS {
        return Err(err(6, "U1 is singular to working precision"));
    }
    dgetrs(Trans::Yes, u1.as_ref(), &ipiv, x.as_mut());
    s.as_mut().submatrix_mut(n, 0, n, n).fill(0.0);
    if !ljobb {
        scale = if lscl { scale / rnorm } else { 1.0 };
    }
    let h = 0.5 * scale;
    let x = Mat::from_fn(n, n, |i, j| (x[(i, j)] + x[(j, i)]) * h);
    Ok(Sb02od { x, rcond, alfar, alfai, beta, s, t, u, rcondl, scale })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::Solve;
    use faer::mat;

    fn care_residual(a: MatRef<'_, f64>, g: MatRef<'_, f64>, q: MatRef<'_, f64>, x: MatRef<'_, f64>) -> f64 {
        (q + a.transpose() * x + x * a - x * g * x).norm_l2()
    }

    #[test]
    fn continuous_g_both_orders() {
        let a = mat![[0.0, 1.0], [0.0, 0.0]];
        let g = mat![[0.0, 0.0], [0.0, 1.0]];
        let q = mat![[1.0, 0.0], [0.0, 2.0]];
        let r = sb02od(Dico::Continuous, Jobb::G, Fact::None, Uplo::Upper, Sort::Stable, a.as_ref(), g.as_ref(), q.as_ref(), None, None, 0.0).unwrap();
        assert!(care_residual(a.as_ref(), g.as_ref(), q.as_ref(), r.x.as_ref()) < 1e-10);
        assert!((r.x[(0, 0)] - 2.0).abs() < 1e-10 && (r.x[(0, 1)] - 1.0).abs() < 1e-10 && (r.x[(1, 1)] - 2.0).abs() < 1e-10);
        let r2 = sb02od(Dico::Continuous, Jobb::B, Fact::None, Uplo::Upper, Sort::Stable, a.as_ref(), mat![[0.0], [1.0]].as_ref(), q.as_ref(), Some(mat![[1.0]].as_ref()), None, 0.0).unwrap();
        assert!((&r2.x - &r.x).norm_l2() < 1e-10);
        assert!(r2.alfar[..2].iter().zip(&r2.beta).all(|(a, b)| a / b < 0.0));
    }

    #[test]
    fn discrete_matches_dare() {
        let a = mat![[1.0, 0.5], [0.0, 0.9]];
        let b = mat![[0.0], [1.0]];
        let q = mat![[1.0, 0.0], [0.0, 1.0]];
        let rr = mat![[2.0]];
        let g = &b * &b.transpose() * 0.5;
        let mut xs = vec![];
        for (jobb, bb, sort) in [(Jobb::B, b.as_ref(), Sort::Stable), (Jobb::B, b.as_ref(), Sort::Unstable), (Jobb::G, g.as_ref(), Sort::Stable)] {
            let r = sb02od(Dico::Discrete, jobb, Fact::None, Uplo::Upper, sort, a.as_ref(), bb, q.as_ref(), Some(rr.as_ref()), None, 0.0).unwrap();
            // X = Q + A'XA - A'XB (R + B'XB)^-1 B'XA
            let x = &r.x;
            let k = (&rr + b.transpose() * x * &b).as_ref().partial_piv_lu().solve(b.transpose() * x * &a);
            let res = &q + a.transpose() * x * &a - a.transpose() * x * &b * k - x;
            assert!(res.norm_l2() < 1e-9, "{res:?}");
            xs.push(r.x);
        }
        // SORT = U gives the anti-stabilizing solution, a different X.
        assert!((&xs[0] - &xs[1]).norm_l2() > 1e-3 && (&xs[0] - &xs[2]).norm_l2() < 1e-9);
    }
}
