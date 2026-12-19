//! SG02AD: descriptor algebraic Riccati equations by deflating subspaces (SSS-SG02AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgges::dgges;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::dorgqr::dorgqr;
use crate::la::dtgsen::dtgsen;
use crate::m::mb02::{mb02pd, mb02vd, Equed, Fact as PdFact};
use crate::s::sb02::{sb02ou, sb02ov, sb02ow, sb02oy, Fact, Jobb, ProblemType};
use crate::types::{Dico, Trans, Uplo};
use faer::{Col, Mat, MatRef};

/// Which eigenvalues lead the ordered Schur form (Fortran SORT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    /// 'S': stable eigenvalues first (stabilizing solution).
    Stable,
    /// 'U': unstable eigenvalues first (anti-stabilizing solution).
    Unstable,
}

/// Result of [`sg02ad`].
#[derive(Debug, Clone)]
pub struct Sg02ad {
    /// The symmetric solution X (n-by-n).
    pub x: Mat<f64>,
    /// Reciprocal 1-norm condition estimate of the system giving X.
    pub rcondu: f64,
    /// Generalized eigenvalues `(alfar + i alfai) / beta` of the 2n-by-2n
    /// pencil, ordered as `sort` asks (the leading n are the closed-loop spectrum for `Sort::Stable`).
    pub alfar: Vec<f64>,
    pub alfai: Vec<f64>,
    pub beta: Vec<f64>,
    /// Ordered real Schur form S (2n-by-2n) of the first pencil matrix; S(2,1) is zero.
    pub s: Mat<f64>,
    /// Ordered upper triangular T (2n-by-2n) of the second pencil matrix.
    pub t: Mat<f64>,
    /// Right transformation U (2n-by-2n); its first n columns are the
    /// orthonormalized basis `[E U11; U21]` used for X.
    pub u: Mat<f64>,
    /// For `Jobb::B`: reciprocal condition number of the compression factor (DWORK(2)).
    pub rcondl: Option<f64>,
    /// With refinement: reciprocal pivot growth factor (DWORK(3)).
    pub pivotu: Option<f64>,
    /// Scaling factor applied to Q, R and L (DWORK(4)).
    pub scale: f64,
    /// IWARN = 1: the solution may be inaccurate (poor scaling or
    /// eigenvalues near the stability boundary).
    pub iwarn: bool,
}

/// SG02AD: solve the continuous-time (1) or discrete-time (2) descriptor
/// algebraic Riccati equation of the SLICOT documentation for X by the
/// method of deflating subspaces.
///
/// * `b`: `B` (n-by-m) for `Jobb::B`, or the `uplo` triangle of `G` for `Jobb::G`.
/// * `q`: `uplo` triangle of `Q` (n-by-n) for `Fact::None`/`Fact::D`, else `C` (p-by-n).
/// * `r`: for `Jobb::B`, `uplo` triangle of `R` (m-by-m) for `Fact::None`/`Fact::C`,
///   else `D` (p-by-m); not referenced for `Jobb::G`.
/// * `l`: cross weighting `L` (n-by-m), `None` for `L = 0` (JOBL = 'Z');
///   not referenced for `Jobb::G`.
/// * `scal`: scale Q, R and L to unit total 1-norm (SCAL = 'G'); only used for `Jobb::B`.
/// * `refine`: use LU with equilibration and iterative refinement (ACC = 'R').
/// * `tol`: lower bound on the reciprocal condition of the compression factor
///   (`<= 0`: machine epsilon); not referenced for `Jobb::G`.
///
/// Errors (`Computation { info }`): 1 singular extended pencil, 2 QZ
/// failure, 3 reordering failure, 4 reordered eigenvalues no longer
/// selected, 5 the stable subspace dimension is not n, 6 spectrum too close
/// to the stability boundary, 7 singular system for X.
///
/// Purpose: Port of SLICOT SG02AD.
/// Reference: Req: SSS-SG02AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sg02ad(
    dico: Dico,
    jobb: Jobb,
    fact: Fact,
    uplo: Uplo,
    sort: Sort,
    a: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: Option<MatRef<'_, f64>>,
    l: Option<MatRef<'_, f64>>,
    scal: bool,
    refine: bool,
    tol: f64,
) -> Result<Sg02ad> {
    let n = a.nrows();
    let nn = 2 * n;
    let discr = dico == Dico::Discrete;
    let ljobb = jobb == Jobb::B;
    let lfacn = fact == Fact::None;
    let lfacr = fact == Fact::D;
    let lfacq = fact == Fact::C;
    let lsort = sort == Sort::Stable;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if ljobb && r.is_none() {
        return Err(Error::IllegalArgument("R"));
    }
    let empty = Sg02ad {
        x: Mat::zeros(n, n),
        rcondu: 0.0,
        alfar: vec![],
        alfai: vec![],
        beta: vec![],
        s: Mat::zeros(0, 0),
        t: Mat::zeros(0, 0),
        u: Mat::zeros(0, 0),
        rcondl: None,
        pivotu: None,
        scale: 1.0,
        iwarn: false,
    };
    if n == 0 {
        return Ok(empty);
    }
    let lscal = scal && ljobb;
    let l = if ljobb { l } else { None };
    // Scale Q, R and L so that norm(Q) + norm(R) + norm(L) = 1 (1-norm),
    // on copies so that the inputs are untouched.
    let mut scale = 1.0;
    let (mut qs, mut rs, mut ls) = (q.to_owned(), r.map(|r| r.to_owned()), l.map(|l| l.to_owned()));
    if lscal {
        let r = r.unwrap();
        scale = if lfacn || lfacr { dlansy(Norm::One, uplo, q) } else { dlange(Norm::One, q) };
        scale += if lfacn || lfacq { dlansy(Norm::One, uplo, r) } else { dlange(Norm::One, r) };
        if let Some(l) = l {
            scale += dlange(Norm::One, l);
        }
        if scale == 0.0 {
            scale = 1.0;
        }
        qs = &qs * faer::Scale(1.0 / scale);
        rs = rs.map(|r| &r * faer::Scale(1.0 / scale));
        ls = ls.map(|l| &l * faer::Scale(1.0 / scale));
    }
    let oy = sb02oy(
        ProblemType::Optimal,
        dico,
        jobb,
        fact,
        uplo,
        a,
        b,
        qs.as_ref(),
        rs.as_ref().map(|r| r.as_ref()),
        ls.as_ref().map(|l| l.as_ref()),
        Some(e),
        tol,
    )?;
    let mut s = oy.af;
    let mut t = oy.bf.ok_or(Error::Computation { info: 1, reason: "extended pencil not formed" })?;

    // Ordered generalized Schur form. For the discrete-time stable case the
    // unstable eigenvalues of the permuted pair (T, S) are computed, exploiting
    // the tendency of QZ to put the largest eigenvalues first.
    let map = |err: Error| match err {
        Error::Computation { info, .. } if info == nn as i32 + 2 => {
            Error::Computation { info: 4, reason: "reordered eigenvalues no longer satisfy the stability condition" }
        }
        Error::Computation { info, .. } if info == nn as i32 + 3 => {
            Error::Computation { info: 3, reason: "reordering of the generalized eigenvalues failed" }
        }
        Error::Computation { .. } => Error::Computation { info: 2, reason: "the QZ algorithm failed" },
        other => other,
    };
    let permuted = discr && lsort;
    let (pa, pb) = if permuted { (&mut t, &mut s) } else { (&mut s, &mut t) };
    let mut g = dgges(pa.as_mut(), pb.as_mut()).map_err(map)?;
    let sel: fn(f64, f64, f64) -> bool = if discr {
        sb02ov
    } else if lsort {
        sb02ow
    } else {
        sb02ou
    };
    let select: Vec<bool> = (0..nn).map(|i| sel(g.alphar[i], g.alphai[i], g.beta[i])).collect();
    let ts = dtgsen(&select, pa.as_mut(), pb.as_mut(), g.q.as_mut(), g.z.as_mut()).map_err(|e| match e {
        Error::Computation { info: 1, .. } => Error::Computation { info: nn as i32 + 3, reason: "" },
        other => other,
    }).map_err(map)?;
    if (0..ts.m).any(|i| !sel(ts.alphar[i], ts.alphai[i], ts.beta[i])) {
        return Err(map(Error::Computation { info: nn as i32 + 2, reason: "" }));
    }
    let mut u = g.z;
    let (mut alfar, mut alfai, mut beta) = (ts.alphar, ts.alphai, ts.beta);
    if permuted {
        for v in [&mut alfar, &mut alfai, &mut beta] {
            v.rotate_left(n);
        }
    }
    if ts.m != n {
        return Err(Error::Computation { info: 5, reason: "the computed dimension of the solution does not equal N" });
    }

    // Take E into account and orthogonalize the basis [E U11; U21].
    let eu = e * u.as_ref().submatrix(0, 0, n, n);
    u.as_mut().submatrix_mut(0, 0, n, n).copy_from(&eu);
    let tau = dgeqrf(u.as_mut().submatrix_mut(0, 0, nn, n));
    let tau = Col::from_fn(tau.len(), |i| tau[i]);
    dorgqr(u.as_mut().submatrix_mut(0, 0, nn, n), tau.as_ref());

    // Symmetry check of U11' U21.
    let u11 = u.as_ref().submatrix(0, 0, n, n);
    let u21 = u.as_ref().submatrix(n, 0, n, n);
    let w = u11.transpose() * u21;
    let (mut u12m, mut asym) = (0.0f64, 0.0f64);
    for j in 0..n {
        for i in 0..n {
            u12m = u12m.max(w[(i, j)].abs());
            asym = asym.max((w[(i, j)] - w[(j, i)]).abs());
        }
    }
    let eps = EPS;
    let seps = eps.sqrt();
    asym -= seps;
    let mut iwarn = false;
    if asym > 0.1 * u12m {
        return Err(Error::Computation { info: 6, reason: "the spectrum is too close to the boundary of the stability domain" });
    } else if asym > seps {
        iwarn = true;
    }

    // Solve X U11 = U21.
    let singular = Error::Computation { info: 7, reason: "singular matrix in the computation of X" };
    let (mut x, rcondu, pivotu) = if refine {
        let mut a11 = u11.to_owned();
        let mut af = Mat::<f64>::zeros(n, n);
        let mut ipiv = vec![0usize; n];
        let mut equed = Equed::None;
        let (mut rr, mut cc) = (vec![0.0; n], vec![0.0; n]);
        let mut bt = u21.transpose().to_owned();
        let res = mb02pd(
            PdFact::Equilibrate,
            Trans::Yes,
            a11.as_mut(),
            af.as_mut(),
            &mut ipiv,
            &mut equed,
            &mut rr,
            &mut cc,
            bt.as_mut(),
        )
        .map_err(|err| match err {
            Error::Computation { .. } => singular.clone(),
            other => other,
        })?;
        if res.ill_conditioned {
            return Err(singular);
        }
        (res.x, res.rcond.unwrap_or(0.0), res.rpvgrw)
    } else {
        let mut lu = u11.to_owned();
        let mut x = u21.to_owned();
        mb02vd(Trans::No, lu.as_mut(), x.as_mut()).map_err(|err| match err {
            Error::Computation { .. } => singular.clone(),
            other => other,
        })?;
        let unorm = dlange(Norm::One, u11);
        let rcondu = dgecon(Norm::One, lu.as_ref(), unorm);
        if rcondu < eps {
            iwarn = true;
        }
        (x, rcondu, None)
    };

    // S(2,1) := 0 (used as workspace by the Fortran).
    s.as_mut().submatrix_mut(n, 0, n, n).fill(0.0);
    // Make X symmetric and undo the scaling.
    for j in 0..n {
        for i in j + 1..n {
            let v = 0.5 * (x[(i, j)] + x[(j, i)]);
            x[(i, j)] = v;
            x[(j, i)] = v;
        }
    }
    if lscal {
        x = &x * faer::Scale(scale);
    }
    Ok(Sg02ad { x, rcondu, alfar, alfai, beta, s, t, u, rcondl: oy.rcond, pivotu, scale, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn care_residual(a: MatRef<f64>, e: MatRef<f64>, b: MatRef<f64>, q: MatRef<f64>, r: MatRef<f64>, x: MatRef<f64>) -> f64 {
        use faer::linalg::solvers::DenseSolveCore;
        let rinv = r.partial_piv_lu().inverse();
        let exb = e.transpose() * x * b;
        let res = q + a.transpose() * x * e + e.transpose() * x * a - &exb * &rinv * exb.transpose();
        res.norm_max()
    }

    #[test]
    fn continuous_all_options() {
        let a = mat![[0.0, 1.0], [0.0, 0.0]];
        let e = mat![[1.0, 0.0], [0.0, 1.0]];
        let b = mat![[0.0], [1.0]];
        let q = mat![[1.0, 0.0], [0.0, 1.0]];
        let r = mat![[1.0]];
        for (scal, refine) in [(false, false), (true, false), (false, true), (true, true)] {
            let res = sg02ad(
                Dico::Continuous,
                Jobb::B,
                Fact::None,
                Uplo::Upper,
                Sort::Stable,
                a.as_ref(),
                e.as_ref(),
                b.as_ref(),
                q.as_ref(),
                Some(r.as_ref()),
                None,
                scal,
                refine,
                0.0,
            )
            .unwrap();
            let s3 = 3f64.sqrt();
            let want = mat![[s3, 1.0], [1.0, s3]];
            assert!((&res.x - &want).norm_max() < 1e-12);
            assert!(care_residual(a.as_ref(), e.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), res.x.as_ref()) < 1e-12);
            for k in 0..2 {
                assert!(res.alfar[k] * res.beta[k] < 0.0);
            }
        }
    }

    #[test]
    fn discrete_descriptor() {
        let a = mat![[0.9, 0.3], [-0.2, 1.1]];
        let e = mat![[1.2, 0.1], [0.0, 0.8]];
        let b = mat![[0.0], [1.0]];
        let q = mat![[1.0, 0.0], [0.0, 2.0]];
        let r = mat![[0.5]];
        for sort_scal in [false, true] {
            let res = sg02ad(
                Dico::Discrete,
                Jobb::B,
                Fact::None,
                Uplo::Upper,
                Sort::Stable,
                a.as_ref(),
                e.as_ref(),
                b.as_ref(),
                q.as_ref(),
                Some(r.as_ref()),
                None,
                sort_scal,
                false,
                0.0,
            )
            .unwrap();
            let x = res.x.as_ref();
            use faer::linalg::solvers::DenseSolveCore;
            let axb = a.transpose() * x * &b;
            let m = &r + b.transpose() * x * &b;
            let minv = m.as_ref().partial_piv_lu().inverse();
            let resid = a.transpose() * x * &a - &axb * &minv * axb.transpose() + &q - e.transpose() * x * &e;
            assert!(resid.norm_max() < 1e-11, "{}", resid.norm_max());
            for k in 0..2 {
                assert!(res.alfar[k].hypot(res.alfai[k]) < res.beta[k].abs());
            }
        }
    }
}
