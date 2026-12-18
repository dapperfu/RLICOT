//! MC03NY: minimal polynomial basis of the right nullspace of a staircase
//! subpencil `s*E(eps) - A(eps)` (SSS-MC03NY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrtrs::dtrtrs;
use crate::la::level3::dgemm;
use crate::types::{Diag, Trans, Uplo};
use faer::{Mat, MatMut};

/// MC03NY: for the `nra`-by-`nca` subpencil `s*e - a` in the staircase form
/// of MB04VD, with column block sizes `imuk` (mu(k)) and row block sizes
/// `inuk` (nu(k)), return `VEPS`, the `nca`-by-`ncv` matrix holding the
/// coefficients `Vij,k` of the basis `V(s)`, laid out as in the SLICOT
/// documentation (`ncv = sum i*(mu(i)-nu(i))`).
///
/// `a` and `e` are overwritten (no useful information on exit). Fails with
/// `Error::Computation { info: k }` when the k-th diagonal block of `a` is
/// not of full row rank.
///
/// Purpose: Nullspace basis step of MC03ND.
/// Rationale: Ported loop by loop since the VEPS layout is the result.
/// Reference: Req: SSS-MC03NY, plans/20261218_173616_complete-slicot-port.md
pub fn mc03ny(mut a: MatMut<'_, f64>, mut e: MatMut<'_, f64>, imuk: &[usize], inuk: &[usize]) -> Result<Mat<f64>> {
    let nblcks = imuk.len();
    let (nra, nca) = (a.nrows(), a.ncols());
    if inuk.len() != nblcks {
        return Err(Error::IllegalArgument("INUK"));
    }
    if e.nrows() != nra || e.ncols() != nca {
        return Err(Error::IllegalArgument("E"));
    }
    if nblcks == 0 || nra == 0 || nca == 0 {
        return Ok(Mat::zeros(nca, 0));
    }
    // 1-based indices below follow the Fortran.
    let mut ec1 = 1;
    let mut ar1 = 1;
    for i in 1..nblcks {
        let nui = inuk[i - 1];
        if nui == 0 {
            break;
        }
        ec1 += imuk[i - 1];
        let ac1 = ec1 - nui;
        let nc = (nca + 1).saturating_sub(ec1);
        let tri = a.as_ref().submatrix(ar1 - 1, ac1 - 1, nui, nui).to_owned();
        dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, tri.as_ref(), e.as_mut().submatrix_mut(ar1 - 1, ec1 - 1, nui, nc))
            .map_err(|_| Error::Computation { info: i as i32, reason: "diagonal block of A not of full row rank" })?;
        for j in 1..=nui {
            for r in 0..j {
                a[(ar1 - 1 + r, ac1 + j - 2)] *= -1.0;
            }
        }
        let tri = a.as_ref().submatrix(ar1 - 1, ac1 - 1, nui, nui).to_owned();
        dtrtrs(Uplo::Upper, Trans::No, Diag::NonUnit, tri.as_ref(), a.as_mut().submatrix_mut(ar1 - 1, ec1 - 1, nui, nc))?;
        ar1 += nui;
    }
    // Cumulative column sizes (Fortran stores them in IMUK temporarily).
    let mut cm = vec![0usize; nblcks + 1];
    let mut ncv = 0;
    for i in 1..=nblcks {
        cm[i] = cm[i - 1] + imuk[i - 1];
        ncv += i * (imuk[i - 1] - inuk[i - 1]);
    }
    let mut veps = Mat::<f64>::zeros(nca, ncv);
    let mut nui = cm[1] - inuk[0];
    for d in 0..nui {
        veps[(d, d)] = 1.0;
    }
    let mut wr1 = cm[1] + 1;
    let mut wc1 = nui + 1;
    for i in 2..=nblcks {
        nui = cm[i] - cm[i - 1] - inuk[i - 1];
        for d in 0..nui {
            veps[(wr1 - 1 + d, wc1 - 1 + d)] = 1.0;
        }
        wr1 = cm[i] + 1;
        wc1 += i * nui;
    }
    let mut vc1 = cm[1] - inuk[0] + 1;
    let mut ari = 1;
    for j in 2..=nblcks {
        let dif = cm[j] - cm[j - 1] - inuk[j - 1];
        ari += inuk[j - 2];
        let mut ark = ari;
        for k in 0..=j - 2 {
            let vc2 = vc1 + dif - 1;
            let ac2 = cm[j - k];
            let mut ar1 = ark;
            ark -= inuk[j - k - 2];
            for i in (1..=j - k - 1).rev() {
                let vr2 = cm[i];
                let ac1 = vr2 + 1;
                let vr1 = ac1 - inuk[i - 1];
                ar1 -= inuk[i - 1];
                let kk = ac2 - vr2;
                let rhs = veps.as_ref().submatrix(ac1 - 1, vc1 - 1, kk, dif).to_owned();
                dgemm(
                    Trans::No,
                    Trans::No,
                    1.0,
                    a.as_ref().submatrix(ar1 - 1, ac1 - 1, inuk[i - 1], kk),
                    rhs.as_ref(),
                    1.0,
                    veps.as_mut().submatrix_mut(vr1 - 1, vc1 - 1, inuk[i - 1], dif),
                );
            }
            let mut er1 = 1;
            for i in 1..=j - k - 1 {
                let vr2 = cm[i];
                let ec1 = vr2 + 1;
                let vr1 = ec1 - inuk[i - 1];
                let kk = ac2 - vr2;
                let rhs = veps.as_ref().submatrix(ec1 - 1, vc1 - 1, kk, dif).to_owned();
                dgemm(
                    Trans::No,
                    Trans::No,
                    1.0,
                    e.as_ref().submatrix(er1 - 1, ec1 - 1, inuk[i - 1], kk),
                    rhs.as_ref(),
                    0.0,
                    veps.as_mut().submatrix_mut(vr1 - 1, vc2, inuk[i - 1], dif),
                );
                er1 += inuk[i - 1];
            }
            vc1 = vc2 + 1;
        }
        vc1 += dif;
    }
    Ok(veps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Pencil s*[0 1] - [1 0] (one row, two columns): nullspace basis is
    /// v(s) = [1; s], i.e. mu = (1, 1), nu = (1, 0).
    #[test]
    fn single_kronecker_block() {
        let mut a = mat![[1.0, 0.0]];
        let mut e = mat![[0.0, 1.0]];
        let veps = mc03ny(a.as_mut(), e.as_mut(), &[1, 1], &[1, 0]).unwrap();
        assert_eq!(veps.ncols(), 2);
        // V(s) = V0 + V1 s must satisfy (s E0 - A0) V(s) = 0.
        let (v0, v1) = (veps.col(0), veps.col(1));
        let (a0, e0) = (mat![[1.0, 0.0]], mat![[0.0, 1.0]]);
        let c0 = &a0 * v0;
        let c1 = &e0 * v0 - &a0 * v1;
        let c2 = &e0 * v1;
        assert!(c0[0].abs() < 1e-14 && c1[0].abs() < 1e-14 && c2[0].abs() < 1e-14);
        assert!(v0.norm_l2() + v1.norm_l2() > 0.5);
    }

    #[test]
    fn rank_deficient_block() {
        let mut a = mat![[0.0, 0.0]];
        let mut e = mat![[0.0, 1.0]];
        let err = mc03ny(a.as_mut(), e.as_mut(), &[1, 1], &[1, 0]).unwrap_err();
        assert!(matches!(err, Error::Computation { info: 1, .. }));
    }
}
