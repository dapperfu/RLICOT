//! MB05OD: matrix exponential exp(A*delta) with an accuracy estimate (SSS-MB05OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlascl, EPS};
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::simd;
use crate::m::mb04::mb04md;
use crate::m::mb05::mb05oy::{mb05oy, BalanceJob};
use crate::types::{Part, Trans};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, Par};

/// MB05OD BALANC: whether A is scaled (balanced) before the computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mb05odBalance {
    /// 'N': no balancing.
    None,
    /// 'S': diagonal scaling by MB04MD.
    Scale,
}

/// Accuracy estimate returned by [`mb05od`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mb05od {
    /// Minimal number of accurate digits in the 1-norm of exp(A*delta).
    pub mdig: i32,
    /// Accurate digits in the 1-norm at the 95% confidence level.
    pub idig: i32,
    /// 0 none; 1 MDIG = 0; 2 IDIG = 0; 3 balancing was not used (MAXRED < 1).
    pub iwarn: i32,
}

/// MB05OD: overwrite square `a` with exp(A*delta) by a diagonal Pade
/// approximant of degree `ndiag` (>= 1; 9 is recommended) with scaling and
/// squaring. Errors: `Computation { info: 1 }` when ||A*delta|| is too large,
/// `info: 2` when the Pade denominator is singular, `info: 3` on overflow
/// while squaring.
///
/// Purpose: Port of SLICOT MB05OD.
/// Reference: Req: SSS-MB05OD, plans/20261218_173616_complete-slicot-port.md
pub fn mb05od(balanc: Mb05odBalance, ndiag: usize, delta: f64, mut a: MatMut<'_, f64>) -> Result<Mb05od> {
    let n = a.nrows();
    if ndiag < 1 {
        return Err(Error::IllegalArgument("NDIAG"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let lbals = balanc == Mb05odBalance::Scale;
    let eps = EPS;
    let ndec = ((1.0 / eps).log10() + 1.0) as i32;
    let mut iwarn = 0;
    if n == 0 {
        return Ok(Mb05od { mdig: ndec, idig: ndec, iwarn });
    }
    let ndecm1 = ndec - 1;
    let underf = f64::MIN_POSITIVE;
    let ovrthr = f64::MAX;
    let ovrth2 = ovrthr.sqrt();
    if delta == 0.0 {
        for j in 0..n {
            for i in 0..n {
                a[(i, j)] = if i == j { 1.0 } else { 0.0 };
            }
        }
        return Ok(Mb05od { mdig: ndecm1, idig: ndecm1, iwarn });
    }
    if n == 1 {
        a[(0, 0)] = (a[(0, 0)] * delta).exp();
        return Ok(Mb05od { mdig: ndecm1, idig: ndecm1, iwarn });
    }
    // Pade coefficients.
    let mut v2 = vec![0.0; ndiag];
    v2[0] = 0.5;
    for i in 2..=ndiag {
        let im1 = i - 1;
        v2[im1] = v2[i - 2] * (ndiag - im1) as f64 / (i * (2 * ndiag - im1)) as f64;
    }
    let base = 2.0f64;
    let vareps = eps * eps * ((base * base - 1.0) / (24.0 * base.ln()));
    let xn = n as f64;
    let mut tr = 0.0;
    for j in 0..n {
        for i in 0..n {
            a[(i, j)] *= delta;
        }
        tr += a[(j, j)];
    }
    let mut avgev = tr / xn;
    if avgev > ovrthr.ln() || avgev < underf.ln() {
        avgev = 0.0;
    }
    if avgev != 0.0 {
        let anorm = dlange(Norm::One, a.as_ref());
        for i in 0..n {
            a[(i, i)] -= avgev;
        }
        if dlange(Norm::One, a.as_ref()) > 0.5 * anorm {
            for i in 0..n {
                a[(i, i)] += avgev;
            }
            avgev = 0.0;
        }
    }
    let mut actbal = balanc;
    let mut v1 = vec![1.0; n];
    if lbals {
        let save = a.to_owned();
        let (scale, maxred) = mb04md(200.0, a.as_mut())?;
        v1 = scale;
        if maxred < 1.0 {
            a.copy_from(&save);
            actbal = Mb05odBalance::None;
            v1 = vec![1.0; n];
            iwarn = 3;
        }
    }
    let mut anorm = dlange(Norm::One, a.as_ref());
    let mut m: i32 = 0;
    if anorm >= 0.5 {
        let mpower = (ovrthr.ln() / 2f64.ln()) as i32;
        m = (anorm.ln() / 2f64.ln()) as i32 + 1;
        if m > mpower {
            return Err(Error::Computation { info: 1, reason: "norm of A*delta is too large" });
        }
        let mut factor = 2f64.powi(m);
        if m + 1 < mpower {
            m += 1;
            factor *= 2.0;
        }
        for j in 0..n {
            for i in 0..n {
                a[(i, j)] *= 1.0 / factor;
            }
        }
    }
    // Numerator (a3) and denominator (a1) of the Pade approximant, column by column;
    // pw[:, k] holds A^(k+2) e_j.
    let ndagm1 = ndiag - 1;
    let mut a1 = Mat::<f64>::zeros(n, n);
    let mut a3 = Mat::<f64>::zeros(n, n);
    let mut pw = Mat::<f64>::zeros(n, ndiag);
    for j in 0..n {
        // Reference: plans/20261219_184953_simd-vectorization.md
        let mut x = simd::mat_col(a.as_ref(), j).into_owned();
        let mut y = vec![0.0; n];
        for k in 0..ndagm1 {
            matvec(a.as_ref(), &x, &mut y);
            for i in 0..n {
                pw[(i, k)] = y[i];
            }
            std::mem::swap(&mut x, &mut y);
        }
        for i in 0..n {
            let mut s = 0.0;
            let mut u = 0.0;
            for k in (1..=ndagm1).rev() {
                let p = v2[k] * pw[(i, k - 1)];
                s += p;
                if (k + 1) % 2 == 0 {
                    u += p;
                } else {
                    u -= p;
                }
            }
            let p = v2[0] * a[(i, j)];
            s += p;
            u -= p;
            if i == j {
                s += 1.0;
                u += 1.0;
            }
            a3[(i, j)] = s;
            a1[(i, j)] = u;
        }
    }
    let (ipiv, sing) = dgetrf(a1.as_mut());
    if sing.is_some() {
        return Err(Error::Computation { info: 2, reason: "Pade denominator is singular" });
    }
    a.copy_from(&a3);
    dgetrs(Trans::No, a1.as_ref(), &ipiv, a.as_mut());
    anorm = dlange(Norm::One, a.as_ref());
    let mut eabs = if anorm >= 1.0 {
        (19.0 * xn + 47.0) * (eps * anorm)
    } else {
        ((19.0 * xn + 47.0) * eps) * anorm
    };
    let var = if m != 0 {
        let mut v = xn * vareps;
        let fnn = (4.0 * xn) / ((xn + 2.0) * (xn + 1.0));
        let gn = ((2.0 * xn + 10.0) * xn - 4.0) / ((xn + 2.0).powi(2) * (xn + 1.0).powi(2));
        for _ in 0..m {
            let temp;
            if anorm > ovrth2 {
                matmul(a1.as_mut(), Accum::Replace, a.as_ref(), a.as_ref(), 1.0 / anorm, Par::Seq);
                let s = dlange(Norm::One, a1.as_ref());
                if anorm <= ovrthr / s {
                    dlascl(Part::Full, 1.0, anorm, a1.as_mut())?;
                    temp = ovrthr;
                } else {
                    return Err(Error::Computation { info: 3, reason: "overflow while squaring" });
                }
            } else {
                matmul(a1.as_mut(), Accum::Replace, a.as_ref(), a.as_ref(), 1.0, Par::Seq);
                temp = anorm * anorm;
            }
            if eabs < 1.0 {
                eabs = (2.0 * anorm + eabs) * eabs + xn * (eps * temp);
            } else if eabs < (1.0 - xn * eps + ovrthr / temp).sqrt() * anorm - anorm {
                eabs = xn * (eps * temp) + 2.0 * (anorm * eabs) + eabs * eabs;
            } else {
                eabs = ovrthr;
            }
            let tmp1 = fnn * v + gn * (temp * vareps);
            v = if tmp1 > ovrthr / temp { ovrthr } else { tmp1 * temp };
            a.copy_from(&a1);
            anorm = dlange(Norm::One, a.as_ref());
        }
        v
    } else {
        (12.0 * xn) * vareps
    };
    let job = if actbal == Mb05odBalance::Scale { BalanceJob::Scale } else { BalanceJob::None };
    mb05oy(job, 0, n - 1, a.as_mut(), &v1)?;
    let eavgev = avgev.exp();
    let emnorm = dlange(Norm::One, a.as_ref());
    let (mut big, mut small) = (1.0f64, 1.0f64);
    let sum2d = if lbals {
        for &u in &v1 {
            big = big.max(u);
            small = small.min(u);
        }
        v1.iter().map(|x| x * x).sum::<f64>().sqrt()
    } else {
        xn.sqrt()
    };
    let mut sd2 = (8.0 * xn * vareps).sqrt() * anorm;
    let mut bd = var.sqrt();
    let ss = bd.max(sd2);
    bd = bd.min(sd2);
    sd2 = ss * (1.0 + (bd / ss).powi(2)).sqrt();
    if sd2 <= 1.0 || sum2d / xn < ovrthr / 2.0 / sd2 {
        sd2 = (2.0 / xn) * sum2d * sd2;
    } else {
        sd2 = ovrthr;
    }
    let mut size = if lbals {
        0.0
    } else if sd2 < ovrthr - emnorm {
        emnorm + sd2
    } else {
        ovrthr
    };
    for j in 0..n {
        let ss: f64 = (0..n).map(|i| a[(i, j)].abs()).sum();
        for i in 0..n {
            a[(i, j)] *= eavgev;
        }
        if lbals {
            size = size.max(ss + sd2 / v1[j]);
        }
    }
    let rerr = big.log10() + eabs.log10() - small.log10() - emnorm.log10() - eps.log10();
    let rerl = if size > emnorm { ((size / emnorm - 1.0) / eps).log10() } else { 0.0 };
    let mut mdig = (ndec - (rerr + 0.5) as i32).min(ndecm1);
    let mut idig = (ndec - (rerl + 0.5) as i32).min(ndecm1);
    if mdig <= 0 {
        mdig = 0;
        iwarn = 1;
    }
    if idig <= 0 {
        idig = 0;
        iwarn = 2;
    }
    Ok(Mb05od { mdig, idig, iwarn })
}

/// `y = A x` as column axpys, so the lanes run over the contiguous rows and
/// each `y[i]` is still summed over `l` in ascending order.
fn matvec(a: faer::MatRef<'_, f64>, x: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    for (l, &xl) in x.iter().enumerate() {
        simd::axpy(xl, &simd::mat_col(a, l), y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_exact() {
        let mut a = mat![[1.0, 0.0], [0.0, -2.0]];
        let r = mb05od(Mb05odBalance::None, 9, 0.5, a.as_mut()).unwrap();
        assert!((a[(0, 0)] - 0.5f64.exp()).abs() < 1e-13);
        assert!((a[(1, 1)] - (-1.0f64).exp()).abs() < 1e-13);
        assert!(a[(0, 1)].abs() < 1e-15 && r.mdig > 10);
    }

    #[test]
    fn nilpotent_and_trivial() {
        let mut a = mat![[0.0, 3.0], [0.0, 0.0]];
        mb05od(Mb05odBalance::Scale, 9, 2.0, a.as_mut()).unwrap();
        assert!((a[(0, 1)] - 6.0).abs() < 1e-12 && (a[(0, 0)] - 1.0).abs() < 1e-14);
        let mut z = mat![[5.0, 1.0], [2.0, 3.0]];
        mb05od(Mb05odBalance::None, 9, 0.0, z.as_mut()).unwrap();
        assert_eq!(z, Mat::<f64>::identity(2, 2));
        assert!(matches!(mb05od(Mb05odBalance::None, 0, 1.0, z.as_mut()), Err(Error::IllegalArgument(_))));
    }
}
