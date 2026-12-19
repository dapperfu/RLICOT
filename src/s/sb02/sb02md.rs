//! SB02MD: algebraic Riccati equation solved by the Schur vector method (SSS-SB02MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlascl, EPS};
use crate::la::dgecon::dgecon;
use crate::la::dgees::dgees;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::dtrsen::dtrsen;
use crate::s::sb02::{sb02mr, sb02ms, sb02mu, sb02mv, sb02mw, Hinv};
use crate::types::{Dico, Part, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Scaling strategy (Fortran SCAL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scal {
    /// 'G': general scaling by the norms of Q and G.
    General,
    /// 'N': no scaling.
    None,
}

/// Which eigenvalues lead the Schur form (Fortran SORT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    /// 'S': stable eigenvalues first.
    Stable,
    /// 'U': unstable eigenvalues first.
    Unstable,
}

/// Results of [`sb02md`].
#[derive(Debug, Clone)]
pub struct Sb02md {
    /// The symmetric solution X (N-by-N).
    pub x: Mat<f64>,
    /// Reciprocal 1-norm condition estimate of U11, the system solved for X.
    pub rcond: f64,
    /// Real parts of the 2N eigenvalues of S; the first N are the closed-loop spectrum.
    pub wr: Vec<f64>,
    /// Imaginary parts of the 2N eigenvalues of S.
    pub wi: Vec<f64>,
    /// Ordered real Schur form of the Hamiltonian or symplectic matrix (S21 = 0).
    pub s: Mat<f64>,
    /// Orthogonal transformation reducing the matrix to `s`.
    pub u: Mat<f64>,
    /// Scaling factor used (1 when not scaled).
    pub scale: f64,
    /// For `Dico::Discrete`, the reciprocal condition number of A.
    pub rconda: Option<f64>,
}

/// SB02MD: solve the continuous-time Riccati equation `Q + A'X + XA - XGX = 0`
/// or the discrete-time one (G = B R^-1 B') by the Schur vector method.
/// Only the `uplo` triangles of `g` and `q` are read; `hinv` is not used for
/// `Dico::Continuous`. For `Dico::Discrete`, `a` is overwritten by `A^-1`.
///
/// Errors (`Computation { info }`): 1 A singular (discrete), 2 QR algorithm
/// failed, 3 reordering failed, 4 the Schur form does not have N selected
/// eigenvalues, 5 U11 is (numerically) singular.
/// Purpose: Schur-method solver of the continuous- and discrete-time Riccati equations.
/// Rationale: DGEES with SORT = 'S' is DGEES followed by DTRSEN, as LAPACK does it.
/// Reference: Req: SSS-SB02MD, plans/20261218_173616_complete-slicot-port.md
pub fn sb02md(
    dico: Dico,
    hinv: Hinv,
    uplo: Uplo,
    scal: Scal,
    sort: Sort,
    mut a: MatMut<'_, f64>,
    g: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
) -> Result<Sb02md> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if g.nrows() != n || g.ncols() != n {
        return Err(Error::IllegalArgument("G"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    let discr = dico == Dico::Discrete;
    let n2 = 2 * n;
    if n == 0 {
        return Ok(Sb02md {
            x: Mat::zeros(0, 0),
            rcond: 1.0,
            wr: vec![],
            wi: vec![],
            s: Mat::zeros(0, 0),
            u: Mat::zeros(0, 0),
            scale: 1.0,
            rconda: discr.then_some(1.0),
        });
    }
    let (qnorm, gnorm) = if scal == Scal::General {
        (dlansy(Norm::One, uplo, q), dlansy(Norm::One, uplo, g))
    } else {
        (0.0, 0.0)
    };
    let (mut s, rconda) = sb02mu(dico, hinv, uplo, a.as_mut(), g, q)
        .map_err(|_| Error::Computation { info: 1, reason: "A is (numerically) singular" })?;
    let iscl = scal == Scal::General && qnorm > gnorm && gnorm > 0.0;
    if iscl {
        dlascl(Part::Full, qnorm, gnorm, s.as_mut().submatrix_mut(n, 0, n, n))?;
        dlascl(Part::Full, gnorm, qnorm, s.as_mut().submatrix_mut(0, n, n, n))?;
    }

    let mut u = Mat::<f64>::zeros(n2, n2);
    let (mut wr, mut wi) = (vec![0.0; n2], vec![0.0; n2]);
    dgees(s.as_mut(), u.as_mut(), &mut wr, &mut wi)
        .map_err(|_| Error::Computation { info: 2, reason: "QR algorithm failed" })?;
    let sel: fn(f64, f64) -> bool = match (discr, sort) {
        (false, Sort::Stable) => sb02mv,
        (false, Sort::Unstable) => sb02mr,
        (true, Sort::Stable) => sb02mw,
        (true, Sort::Unstable) => sb02ms,
    };
    let select: Vec<bool> = (0..n2).map(|k| sel(wr[k], wi[k])).collect();
    dtrsen(s.as_mut(), Some(u.as_mut()), &select, &mut wr, &mut wi)
        .map_err(|_| Error::Computation { info: 3, reason: "Schur form reordering failed" })?;
    // DGEES SDIM: selected eigenvalues of the reordered form.
    let nrot = (0..n2).filter(|&k| sel(wr[k], wi[k])).count();
    if discr && hinv == Hinv::Direct {
        for k in 0..n {
            wr.swap(k, n + k);
            wi.swap(k, n + k);
        }
    }
    if nrot != n {
        return Err(Error::Computation { info: 4, reason: "Schur form has not N selected eigenvalues" });
    }

    let u11 = u.as_ref().submatrix(0, 0, n, n);
    let unorm = dlange(Norm::One, u11);
    let mut lu = u11.to_owned();
    let (ipiv, info) = dgetrf(lu.as_mut());
    if info.is_some() {
        return Err(Error::Computation { info: 5, reason: "U11 is singular" });
    }
    let rcond = dgecon(Norm::One, lu.as_ref(), unorm);
    if rcond < EPS {
        return Err(Error::Computation { info: 5, reason: "U11 is numerically singular" });
    }
    // X' = U11^-T U21', i.e. X U11 = U21.
    let mut x = u.as_ref().submatrix(n, 0, n, n).transpose().to_owned();
    dgetrs(Trans::Yes, lu.as_ref(), &ipiv, x.as_mut());
    s.as_mut().submatrix_mut(n, 0, n, n).fill(0.0);
    for j in 0..n {
        for i in j + 1..n {
            let v = 0.5 * (x[(i, j)] + x[(j, i)]);
            x[(i, j)] = v;
            x[(j, i)] = v;
        }
    }
    if iscl {
        dlascl(Part::Full, gnorm, qnorm, x.as_mut())?;
    }
    Ok(Sb02md {
        x,
        rcond,
        wr,
        wi,
        s,
        u,
        scale: if iscl { qnorm / gnorm } else { 1.0 },
        rconda,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;
    use faer::mat;

    #[test]
    fn continuous_example() {
        let mut a = mat![[0.0, 1.0], [0.0, 0.0]];
        let q = mat![[1.0, 0.0], [0.0, 2.0]];
        let g = mat![[0.0, 0.0], [0.0, 1.0]];
        let r = sb02md(Dico::Continuous, Hinv::Direct, Uplo::Upper, Scal::None, Sort::Stable, a.as_mut(), g.as_ref(), q.as_ref())
            .unwrap();
        let e = mat![[2.0, 1.0], [1.0, 2.0]];
        assert!((&r.x - &e).norm_max() < 1e-10);
        assert!(r.wr[..2].iter().all(|&w| w < 0.0));
    }

    #[test]
    fn discrete_residual() {
        let a0 = mat![[0.9, 0.3], [0.0, 1.1]];
        let q = mat![[1.0, 0.0], [0.0, 1.0]];
        let g = mat![[0.0, 0.0], [0.0, 1.0]];
        for hinv in [Hinv::Direct, Hinv::Inverse] {
            let mut a1 = a0.clone();
            let r = sb02md(Dico::Discrete, hinv, Uplo::Upper, Scal::General, Sort::Stable, a1.as_mut(), g.as_ref(), q.as_ref())
                .unwrap();
            // X = A' X (I + G X)^-1 A + Q.
            let x = &r.x;
            let m = Mat::<f64>::identity(2, 2) + &g * x;
            let mi = m.partial_piv_lu().inverse();
            let res = a0.transpose() * x * mi * &a0 + &q - x;
            assert!(res.norm_max() < 1e-10, "{hinv:?}");
            // HINV = 'D' swaps the halves, so its leading half is the unselected one (Fortran doc).
            let inside = hinv == Hinv::Inverse;
            assert!(r.wr[..2].iter().zip(&r.wi[..2]).all(|(a, b)| (a.hypot(*b) < 1.0) == inside));
        }
    }

    #[test]
    fn bad_shape() {
        let mut a = Mat::<f64>::zeros(2, 3);
        let q = Mat::<f64>::zeros(2, 2);
        assert!(sb02md(Dico::Continuous, Hinv::Direct, Uplo::Upper, Scal::None, Sort::Stable, a.as_mut(), q.as_ref(), q.as_ref()).is_err());
    }
}
