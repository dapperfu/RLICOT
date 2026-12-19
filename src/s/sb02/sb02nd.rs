//! SB02ND: optimal state feedback matrix of a linear-quadratic problem (SSS-SB02ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::dsycon::dsycon;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytrs::dsytrs;
use crate::la::dtrcon::{dpocon, dtrcon};
use crate::m::mb04::mb04kd;
use crate::types::{Diag, Dico, Part, Uplo};
use faer::{Mat, MatMut, MatRef, Side};

/// How R is given (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RFact {
    /// 'N': R itself (its `uplo` triangle).
    NotFactored,
    /// 'D': a P-by-M matrix D with R = D'D.
    D,
    /// 'C': the Cholesky factor of R (its `uplo` triangle, as from DPOTRF).
    Cholesky,
    /// 'U': the UdU' or LdL' factors from DSYTRF; only for `Dico::Continuous`.
    Indefinite,
}

/// Factorization of the coefficient matrix finally used (OUFACT(1)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RFactor {
    /// 1: Cholesky.
    Cholesky,
    /// 2: UdU' or LdL'.
    Indefinite,
}

/// Factorization of X used in the discrete-time update (OUFACT(2)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XFactor {
    /// 1: Cholesky; `x` holds its upper triangular factor.
    Cholesky,
    /// 2: spectral; `x` holds the orthonormal eigenvectors.
    Spectral,
}

/// Results of [`sb02nd`].
#[derive(Debug, Clone)]
pub struct Sb02nd {
    /// The M-by-N optimal feedback matrix F.
    pub f: Mat<f64>,
    /// M-by-M array whose `uplo` triangle holds the factor of R (or R + B'XB) finally used.
    pub r: Mat<f64>,
    /// DSYTRF pivots (LAPACK form) when `rfactor` is `Indefinite`.
    pub ipiv: Vec<isize>,
    /// OUFACT(1).
    pub rfactor: RFactor,
    /// OUFACT(2); `None` for `Dico::Continuous` or `RFact::NotFactored`.
    pub xfactor: Option<XFactor>,
    /// Reciprocal condition number of R (continuous) or R + B'XB (discrete).
    pub rcond: f64,
    /// Eigenvalues of X in ascending order when `xfactor` is `Spectral`.
    pub xeig: Option<Vec<f64>>,
}

/// SB02ND: `F = (R + B'XB)^-1 (B'XA + L')` (`Dico::Discrete`) or
/// `F = R^-1 (B'X + L')` (`Dico::Continuous`). `a` is not referenced for
/// `Dico::Continuous`; `l = None` means L = 0. `r` is M-by-M (P-by-M D for
/// `RFact::D`); `ipiv` and `rnorm` (the 1-norm of the original R) are used
/// only for `RFact::Indefinite`. For `Dico::Discrete` with `RFact::D` or
/// `RFact::Cholesky`, `x` is overwritten by its Cholesky factor or eigenvectors.
///
/// Errors (`Computation { info }`): i in 1..=M, D(i,i) of the UdU'/LdL'
/// factor is zero; M+1, the coefficient matrix is numerically singular;
/// M+2, the eigenvalues of X did not converge.
/// Purpose: optimal feedback gain from a Riccati solution (SB02MD/SB02OD).
/// Rationale: DSYEV is faer's self-adjoint eigensolver; the MB04KD update is invariant to eigenvector signs and order.
/// Reference: Req: SSS-SB02ND, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb02nd(
    dico: Dico,
    fact: RFact,
    uplo: Uplo,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    ipiv: &[isize],
    l: Option<MatRef<'_, f64>>,
    mut x: MatMut<'_, f64>,
    rnorm: f64,
) -> Result<Sb02nd> {
    let discr = dico == Dico::Discrete;
    let n = b.nrows();
    let m = b.ncols();
    let p = r.nrows();
    if discr && fact == RFact::Indefinite {
        return Err(Error::IllegalArgument("FACT"));
    }
    if discr && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if r.ncols() != m || (fact != RFact::D && p != m) {
        return Err(Error::IllegalArgument("R"));
    }
    if let Some(l) = l {
        if l.nrows() != n || l.ncols() != m {
            return Err(Error::IllegalArgument("L"));
        }
    }
    if x.nrows() != n || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    if fact == RFact::Indefinite && (rnorm < 0.0 || ipiv.len() < m) {
        return Err(Error::IllegalArgument("RNORM"));
    }
    let lower = uplo == Uplo::Lower;
    let mut out = Sb02nd {
        f: Mat::zeros(m, n),
        r: Mat::zeros(m, m),
        ipiv: vec![],
        rfactor: RFactor::Cholesky,
        xfactor: None,
        rcond: 1.0,
        xeig: None,
    };
    if n == 0 || m == 0 || (fact == RFact::D && p == 0) {
        return Ok(out);
    }
    let singular = |m: usize| Error::Computation { info: m as i32 + 1, reason: "coefficient matrix is numerically singular" };

    // B'X.
    let mut f = b.transpose() * x.as_ref();
    let mut rr = Mat::<f64>::zeros(m, m);
    let mut rnormp = 0.0;
    if fact == RFact::NotFactored {
        rr.copy_from(r);
        if discr {
            let fb = &f * b;
            for j in 0..m {
                for i in 0..=j {
                    if lower {
                        rr[(j, i)] += fb[(j, i)];
                    } else {
                        rr[(i, j)] += fb[(i, j)];
                    }
                }
            }
        }
        rnormp = dlansy(Norm::One, uplo, rr.as_ref());
    }
    if discr {
        f = &f * a;
    }
    if let Some(l) = l {
        f += l.transpose();
    }

    let mut ipv = vec![];
    if fact != RFact::NotFactored {
        if fact == RFact::D {
            let mut d = r.to_owned();
            dgeqrf(d.as_mut());
            for i in 0..m.min(p) {
                let sg = if d[(i, i)] < 0.0 { -1.0 } else { 1.0 };
                for j in i..m {
                    rr[(i, j)] = sg * d[(i, j)];
                }
            }
            if lower {
                for i in 0..m {
                    for j in 0..i {
                        rr[(i, j)] = rr[(j, i)];
                    }
                }
            }
            if p < m && !discr {
                out.r = rr;
                out.rcond = 0.0;
                return Err(singular(m));
            }
        } else {
            rr.copy_from(r);
            if fact == RFact::Indefinite {
                ipv = ipiv[..m].to_vec();
            }
        }
        if discr {
            let mut bb = b.to_owned();
            let mut xc = x.as_ref().to_owned();
            if dpotrf(Uplo::Upper, xc.as_mut()).is_ok() {
                out.xfactor = Some(XFactor::Cholesky);
                for j in 0..n {
                    for i in 0..=j {
                        x[(i, j)] = xc[(i, j)];
                    }
                }
                let u = Mat::from_fn(n, n, |i, j| if i <= j { xc[(i, j)] } else { 0.0 });
                bb = &u * &bb;
            } else {
                out.xfactor = Some(XFactor::Spectral);
                let xs = Mat::from_fn(n, n, |i, j| if i >= j { x[(i, j)] } else { x[(j, i)] });
                let evd = xs
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|_| Error::Computation { info: m as i32 + 2, reason: "eigenvalues of X did not converge" })?;
                let ev: Vec<f64> = (0..n).map(|i| evd.S().column_vector()[i]).collect();
                let temp = ev[n - 1].abs() * EPS;
                let mut jz = 0;
                while jz < n && ev[jz].abs() <= temp {
                    jz += 1;
                }
                let uvec = evd.U().to_owned();
                bb = uvec.transpose() * &bb;
                for i in 0..n {
                    let s = if i < jz { 0.0 } else { ev[i].abs().sqrt() };
                    for j in 0..m {
                        bb[(i, j)] *= s;
                    }
                }
                x.copy_from(&uvec);
                out.xeig = Some(ev);
            }
            if lower {
                for i in 1..m {
                    for j in 0..i {
                        rr[(j, i)] = rr[(i, j)];
                    }
                }
            }
            let mut e1 = Mat::<f64>::zeros(n, 0);
            let mut e2 = Mat::<f64>::zeros(m, 0);
            mb04kd(Part::Full, rr.as_mut(), bb.as_mut(), e1.as_mut(), e2.as_mut())?;
            for i in 0..m {
                if rr[(i, i)] < 0.0 {
                    for j in i..m {
                        rr[(i, j)] = -rr[(i, j)];
                    }
                }
            }
            if lower {
                for i in 1..m {
                    for j in 0..i {
                        rr[(i, j)] = rr[(j, i)];
                    }
                }
            }
        }
        let rcond = if fact != RFact::Indefinite {
            out.rfactor = RFactor::Cholesky;
            dtrcon(Norm::One, uplo, Diag::NonUnit, rr.as_ref())
        } else {
            out.rfactor = RFactor::Indefinite;
            dsycon(uplo, rr.as_ref(), &ipv, rnorm)
        };
        out.rcond = rcond;
        if rcond < EPS {
            out.r = rr;
            return Err(singular(m));
        }
    } else {
        // Save the triangle in the other one, then try Cholesky.
        for i in 0..m {
            for j in 0..i {
                if lower {
                    rr[(j, i)] = rr[(i, j)];
                } else {
                    rr[(i, j)] = rr[(j, i)];
                }
            }
        }
        let saved = rr.clone();
        if dpotrf(uplo, rr.as_mut()).is_ok() {
            out.rfactor = RFactor::Cholesky;
            out.rcond = dpocon(uplo, rr.as_ref(), rnormp);
            if out.rcond < EPS {
                out.r = rr;
                return Err(singular(m));
            }
        } else {
            rr = saved;
            out.rfactor = RFactor::Indefinite;
            let (pv, info) = dsytrf(uplo, rr.as_mut());
            ipv = pv;
            if let Some(i) = info {
                return Err(Error::Computation { info: i as i32, reason: "d factor is exactly singular" });
            }
            out.rcond = dsycon(uplo, rr.as_ref(), &ipv, rnormp);
            if out.rcond < EPS {
                out.r = rr;
                return Err(singular(m));
            }
        }
    }

    match out.rfactor {
        RFactor::Cholesky => dpotrs(uplo, rr.as_ref(), f.as_mut()),
        RFactor::Indefinite => dsytrs(uplo, rr.as_ref(), &ipv, f.as_mut()),
    }
    out.f = f;
    out.r = rr;
    out.ipiv = ipv;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn check(dico: Dico, fact: RFact, uplo: Uplo, rin: &Mat<f64>, rfull: &Mat<f64>, x0: &Mat<f64>, with_l: bool) {
        let a = mat![[0.5, 1.0, 0.0], [0.0, -0.3, 0.2], [0.1, 0.0, 0.7]];
        let b = mat![[1.0, 0.0], [0.5, 1.0], [0.0, 2.0]];
        let l = mat![[0.1, 0.0], [0.0, 0.2], [0.3, -0.1]];
        let mut x = x0.clone();
        let res = sb02nd(dico, fact, uplo, a.as_ref(), b.as_ref(), rin.as_ref(), &[], with_l.then(|| l.as_ref()), x.as_mut(), 0.0)
            .unwrap();
        let (coef, mut rhs) = if dico == Dico::Discrete {
            (rfull + b.transpose() * x0 * &b, b.transpose() * x0 * &a)
        } else {
            (rfull.clone(), b.transpose() * x0)
        };
        if with_l {
            rhs += l.transpose();
        }
        let e = &coef * &res.f - &rhs;
        assert!(e.norm_max() < 1e-12, "{dico:?} {fact:?} {uplo:?}");
    }

    #[test]
    fn all_paths() {
        let rpd = mat![[2.0, 0.5], [0.5, 1.0]];
        let rind = mat![[0.0, 1.0], [1.0, 0.0]];
        let xpd = mat![[2.0, 0.3, 0.0], [0.3, 1.0, 0.1], [0.0, 0.1, 1.5]];
        let xpsd = mat![[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for dico in [Dico::Continuous, Dico::Discrete] {
                check(dico, RFact::NotFactored, uplo, &rpd, &rpd, &xpd, true);
                let d = mat![[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]];
                let dd = d.transpose() * &d;
                check(dico, RFact::D, uplo, &d, &dd, &xpd, false);
                check(dico, RFact::D, uplo, &d, &dd, &xpsd, true);
                let mut c = rpd.clone();
                dpotrf(uplo, c.as_mut()).unwrap();
                for i in 0..2 {
                    for j in 0..2 {
                        if (uplo == Uplo::Upper && i > j) || (uplo == Uplo::Lower && i < j) {
                            c[(i, j)] = 0.0;
                        }
                    }
                }
                check(dico, RFact::Cholesky, uplo, &c, &rpd, &xpsd, false);
            }
            check(Dico::Continuous, RFact::NotFactored, uplo, &rind, &rind, &xpd, true);
        }
    }

    #[test]
    fn indefinite_given() {
        let rind = mat![[1.0, 3.0], [3.0, -2.0]];
        let mut fct = rind.clone();
        let (pv, _) = dsytrf(Uplo::Upper, fct.as_mut());
        let b = mat![[1.0, 0.0], [0.0, 1.0]];
        let mut x = mat![[1.0, 0.0], [0.0, 2.0]];
        let a = Mat::<f64>::zeros(0, 0);
        let r = sb02nd(Dico::Continuous, RFact::Indefinite, Uplo::Upper, a.as_ref(), b.as_ref(), fct.as_ref(), &pv, None, x.as_mut(), 5.0)
            .unwrap();
        assert_eq!(r.rfactor, RFactor::Indefinite);
        let e = &rind * &r.f - b.transpose() * mat![[1.0, 0.0], [0.0, 2.0]];
        assert!(e.norm_max() < 1e-12);
    }

    #[test]
    fn singular_continuous_d() {
        let d = mat![[1.0, 2.0]];
        let b = mat![[1.0, 0.0]];
        let mut x = mat![[1.0]];
        let a = Mat::<f64>::zeros(0, 0);
        let e = sb02nd(Dico::Continuous, RFact::D, Uplo::Upper, a.as_ref(), b.as_ref(), d.as_ref(), &[], None, x.as_mut(), 0.0);
        assert!(matches!(e, Err(Error::Computation { info: 3, .. })));
    }
}
