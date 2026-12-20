//! SB02MT: `G = B*inv(R)*B'`, `A - B*inv(R)*L'`, `Q - L*inv(R)*L'` (SSS-SB02MT).
//! Reference: Req: SSS-SB02MT, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlansy::{dlansy, Norm};
use crate::la::dpotrf::dpotrf;
use crate::la::simd::{axpy, dot, mat_col, with_mat_col};
use crate::la::dsycon::dsycon;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytrs::dsytrs;
use crate::la::dtrcon::dpocon;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dsyrk};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// How `R` is given (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb02mtFact {
    /// 'N': `R` itself (its `uplo` triangle; the other triangle is used as workspace).
    NotFactored,
    /// 'C': the Cholesky factor of `R` (DPOTRF form).
    Cholesky,
    /// 'U': the UdU'/LdL' factors of `R` (DSYTRF form) with `ipiv`.
    Indefinite,
}

/// Outputs of [`sb02mt`] besides the overwritten matrices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb02mt {
    /// Fortran OUFACT: 1 Cholesky factorization used, 2 UdU'/LdL'.
    pub oufact: i32,
    /// Reciprocal condition number of `R` (FACT = 'N' only).
    pub rcond: Option<f64>,
}

/// SB02MT: with `R` symmetric (m-by-m), compute `G = B*inv(R)*B'` (`jobg`)
/// and, when `jobl` (L nonzero), `A := A - B*inv(R)*L'` and `Q := Q - L*inv(R)*L'`.
/// Only the `uplo` triangles of `R`, `Q`, `G` are used. With a Cholesky
/// factorization, `B` and `L` are overwritten by `B*inv(chol(R))`, `L*inv(chol(R))`.
/// `a`, `q`, `l` are not referenced unless `jobl`; `g` unless `jobg`.
/// `ipiv` is input for `Indefinite` and output when OUFACT = 2.
///
/// Errors (`Computation`): `i <= m` d(i,i) exactly zero (DSYTRF),
/// `m+1` `R` numerically singular (rcond < eps). In both cases `r`
/// already holds the factorization, as in the Fortran.
///
/// Purpose: Removes the cross-weighting `L` before the Riccati solvers.
/// Rationale: Ported faithfully, including the Cholesky-then-DSYTRF fallback for FACT = 'N'.
/// Reference: Req: SSS-SB02MT, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb02mt(
    jobg: bool,
    jobl: bool,
    fact: Sb02mtFact,
    uplo: Uplo,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut r: MatMut<'_, f64>,
    mut l: MatMut<'_, f64>,
    ipiv: &mut Vec<isize>,
    mut g: MatMut<'_, f64>,
) -> Result<Sb02mt> {
    let n = b.nrows();
    let m = b.ncols();
    let up = uplo == Uplo::Upper;
    if jobl && (a.nrows() != n || a.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if jobl && (q.nrows() != n || q.ncols() != n) {
        return Err(Error::IllegalArgument("Q"));
    }
    if r.nrows() != m || r.ncols() != m {
        return Err(Error::IllegalArgument("R"));
    }
    if jobl && (l.nrows() != n || l.ncols() != m) {
        return Err(Error::IllegalArgument("L"));
    }
    if jobg && (g.nrows() != n || g.ncols() != n) {
        return Err(Error::IllegalArgument("G"));
    }
    if fact == Sb02mtFact::Indefinite && ipiv.len() < m {
        return Err(Error::IllegalArgument("IPIV"));
    }
    let mut oufact = match fact {
        Sb02mtFact::Cholesky => 1,
        Sb02mtFact::Indefinite => 2,
        Sb02mtFact::NotFactored => 0,
    };
    let lfacta = fact != Sb02mtFact::NotFactored;
    if n == 0 || m == 0 || !(jobl || jobg) {
        return Ok(Sb02mt { oufact, rcond: if lfacta { None } else { Some(1.0) } });
    }
    let mut rcond = None;
    if !lfacta {
        let rnorm = dlansy(Norm::One, uplo, r.as_ref());
        let diag: Vec<f64> = (0..m).map(|i| r[(i, i)]).collect();
        // Save R in the opposite triangle.
        for j in 1..m {
            for i in 0..j {
                if up {
                    r[(j, i)] = r[(i, j)];
                } else {
                    r[(i, j)] = r[(j, i)];
                }
            }
        }
        if dpotrf(uplo, r.as_mut()).is_ok() {
            let rc = dpocon(uplo, r.as_ref(), rnorm);
            oufact = 1;
            if rc < EPS {
                return Err(Error::Computation { info: m as i32 + 1, reason: "R is numerically singular" });
            }
            rcond = Some(rc);
        } else {
            for i in 0..m {
                r[(i, i)] = diag[i];
            }
            for j in 1..m {
                for i in 0..j {
                    if up {
                        r[(i, j)] = r[(j, i)];
                    } else {
                        r[(j, i)] = r[(i, j)];
                    }
                }
            }
            let (p, info) = dsytrf(uplo, r.as_mut());
            *ipiv = p;
            oufact = 2;
            if let Some(i) = info {
                return Err(Error::Computation { info: i as i32, reason: "d factor of R is exactly singular" });
            }
            let rc = dsycon(uplo, r.as_ref(), ipiv, rnorm);
            if rc < EPS {
                return Err(Error::Computation { info: m as i32 + 1, reason: "R is numerically singular" });
            }
            rcond = Some(rc);
        }
    }
    if oufact == 1 {
        let tr = if up { Trans::No } else { Trans::Yes };
        dtrsm(Side::Right, uplo, tr, Diag::NonUnit, 1.0, r.as_ref(), b.as_mut());
        if jobg {
            dsyrk(uplo, Trans::No, 1.0, b.as_ref(), 0.0, g.as_mut());
        }
        if jobl {
            dtrsm(Side::Right, uplo, tr, Diag::NonUnit, 1.0, r.as_ref(), l.as_mut());
            dgemm(Trans::No, Trans::Yes, -1.0, b.as_ref(), l.as_ref(), 1.0, a.as_mut());
            dsyrk(uplo, Trans::No, -1.0, l.as_ref(), 1.0, q.as_mut());
        }
    } else {
        let ip = &ipiv[..m];
        // W = inv(R)*B' (m-by-n).
        let mut w: Mat<f64> = b.as_ref().transpose().to_owned();
        dsytrs(uplo, r.as_ref(), ip, w.as_mut());
        if jobg {
            for j in 0..n {
                // Reference: plans/20261219_184953_simd-vectorization.md
                if up {
                    with_mat_col(g.as_mut(), j, |gc| {
                        gc[..=j].fill(0.0);
                        for k in 0..m {
                            axpy(w[(k, j)], &mat_col(b.as_ref(), k)[..=j], &mut gc[..=j]);
                        }
                    });
                } else {
                    let bj: Vec<f64> = (0..m).map(|k| b[(j, k)]).collect();
                    for i in 0..=j {
                        g[(j, i)] = dot(&mat_col(w.as_ref(), i), &bj);
                    }
                }
            }
        }
        if jobl {
            let mut w: Mat<f64> = l.as_ref().transpose().to_owned();
            dsytrs(uplo, r.as_ref(), ip, w.as_mut());
            dgemm(Trans::No, Trans::No, -1.0, b.as_ref(), w.as_ref(), 1.0, a.as_mut());
            for j in 0..n {
                // Reference: plans/20261219_184953_simd-vectorization.md
                if up {
                    with_mat_col(q.as_mut(), j, |qc| {
                        for k in 0..m {
                            axpy(-w[(k, j)], &mat_col(l.as_ref(), k)[..=j], &mut qc[..=j]);
                        }
                    });
                } else {
                    let lj: Vec<f64> = (0..m).map(|k| l[(j, k)]).collect();
                    for i in 0..=j {
                        q[(j, i)] += -dot(&mat_col(w.as_ref(), i), &lj);
                    }
                }
            }
        }
    }
    Ok(Sb02mt { oufact, rcond })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn formulas() {
        let a0 = mat![[1.0, 2.0], [3.0, 4.0]];
        let b0 = mat![[1.0, 0.5], [0.0, 2.0]];
        let q0 = mat![[3.0, 1.0], [1.0, 5.0]];
        let l0 = mat![[0.2, 0.1], [0.3, -0.4]];
        for r0 in [mat![[2.0, 0.5], [0.5, 1.0]], mat![[1.0, 2.0], [2.0, -1.0]]] {
            let det = r0[(0, 0)] * r0[(1, 1)] - r0[(0, 1)] * r0[(1, 0)];
            let rinv = mat![[r0[(1, 1)] / det, -r0[(0, 1)] / det], [-r0[(1, 0)] / det, r0[(0, 0)] / det]];
            let g_e: Mat<f64> = &b0 * &rinv * b0.transpose();
            let a_e: Mat<f64> = &a0 - &b0 * &rinv * l0.transpose();
            let q_e: Mat<f64> = &q0 - &l0 * &rinv * l0.transpose();
            for uplo in [Uplo::Upper, Uplo::Lower] {
                let (mut a, mut b, mut q, mut r, mut l) = (a0.clone(), b0.clone(), q0.clone(), r0.clone(), l0.clone());
                let mut g = Mat::<f64>::zeros(2, 2);
                let mut ip = vec![];
                sb02mt(
                    true,
                    true,
                    Sb02mtFact::NotFactored,
                    uplo,
                    a.as_mut(),
                    b.as_mut(),
                    q.as_mut(),
                    r.as_mut(),
                    l.as_mut(),
                    &mut ip,
                    g.as_mut(),
                )
                .unwrap();
                assert!((&a - &a_e).norm_max() < 1e-13);
                for (i, j) in [(0, 0), (1, 1), if uplo == Uplo::Upper { (0, 1) } else { (1, 0) }] {
                    assert!((g[(i, j)] - g_e[(i, j)]).abs() < 1e-13);
                    assert!((q[(i, j)] - q_e[(i, j)]).abs() < 1e-13);
                }
            }
        }
    }
}
