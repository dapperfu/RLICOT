//! DLAIC1: one step of incremental condition estimation.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::EPS;
use faer::ColRef;

/// Which singular value DLAIC1 tracks (Fortran JOB = 1 or 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extreme {
    /// JOB = 1: the largest singular value.
    Largest,
    /// JOB = 2: the smallest singular value.
    Smallest,
}

/// DLAIC1: given `sest`, the estimate of the extreme singular value of the
/// j-by-j triangular `L` with approximate singular vector `x`, and a new
/// column `(w, gamma)`, returns `(sestpr, s, c)` with `sestpr` the estimate for
/// the enlarged matrix and `(s*x, c)` its approximate singular vector.
pub fn dlaic1(job: Extreme, x: ColRef<'_, f64>, sest: f64, w: ColRef<'_, f64>, gamma: f64) -> (f64, f64, f64) {
    let eps = EPS;
    let alpha: f64 = (0..x.nrows()).map(|i| x[i] * w[i]).sum();
    let (absalp, absgam, absest) = (alpha.abs(), gamma.abs(), sest.abs());
    let sgn = |v: f64| 1.0f64.copysign(v);
    match job {
        Extreme::Largest => {
            if sest == 0.0 {
                let s1 = absgam.max(absalp);
                if s1 == 0.0 {
                    return (0.0, 0.0, 1.0);
                }
                let (s, c) = (alpha / s1, gamma / s1);
                let tmp = (s * s + c * c).sqrt();
                (s1 * tmp, s / tmp, c / tmp)
            } else if absgam <= eps * absest {
                let tmp = absest.max(absalp);
                let (s1, s2) = (absest / tmp, absalp / tmp);
                (tmp * (s1 * s1 + s2 * s2).sqrt(), 1.0, 0.0)
            } else if absalp <= eps * absest {
                if absgam <= absest { (absest, 1.0, 0.0) } else { (absgam, 0.0, 1.0) }
            } else if absest <= eps * absalp || absest <= eps * absgam {
                let (s1, s2) = (absgam, absalp);
                if s1 <= s2 {
                    let tmp = s1 / s2;
                    let s = (1.0 + tmp * tmp).sqrt();
                    (s2 * s, sgn(alpha) / s, (gamma / s2) / s)
                } else {
                    let tmp = s2 / s1;
                    let c = (1.0 + tmp * tmp).sqrt();
                    (s1 * c, (alpha / s1) / c, sgn(gamma) / c)
                }
            } else {
                let zeta1 = alpha / absest;
                let zeta2 = gamma / absest;
                let b = (1.0 - zeta1 * zeta1 - zeta2 * zeta2) * 0.5;
                let c = zeta1 * zeta1;
                let t = if b > 0.0 { c / (b + (b * b + c).sqrt()) } else { (b * b + c).sqrt() - b };
                let sine = -zeta1 / t;
                let cosine = -zeta2 / (1.0 + t);
                let tmp = (sine * sine + cosine * cosine).sqrt();
                ((t + 1.0).sqrt() * absest, sine / tmp, cosine / tmp)
            }
        }
        Extreme::Smallest => {
            if sest == 0.0 {
                let (sine, cosine) = if absgam.max(absalp) == 0.0 { (1.0, 0.0) } else { (-gamma, alpha) };
                let s1 = sine.abs().max(cosine.abs());
                let (s, c) = (sine / s1, cosine / s1);
                let tmp = (s * s + c * c).sqrt();
                (0.0, s / tmp, c / tmp)
            } else if absgam <= eps * absest {
                (absgam, 0.0, 1.0)
            } else if absalp <= eps * absest {
                if absgam <= absest { (absgam, 0.0, 1.0) } else { (absest, 1.0, 0.0) }
            } else if absest <= eps * absalp || absest <= eps * absgam {
                let (s1, s2) = (absgam, absalp);
                if s1 <= s2 {
                    let tmp = s1 / s2;
                    let c = (1.0 + tmp * tmp).sqrt();
                    (absest * (tmp / c), -(gamma / s2) / c, sgn(alpha) / c)
                } else {
                    let tmp = s2 / s1;
                    let s = (1.0 + tmp * tmp).sqrt();
                    (absest / s, -sgn(gamma) / s, (alpha / s1) / s)
                }
            } else {
                let zeta1 = alpha / absest;
                let zeta2 = gamma / absest;
                let norma = (1.0 + zeta1 * zeta1 + (zeta1 * zeta2).abs()).max((zeta1 * zeta2).abs() + zeta2 * zeta2);
                let test = 1.0 + 2.0 * (zeta1 - zeta2) * (zeta1 + zeta2);
                let (sine, cosine, sestpr);
                if test >= 0.0 {
                    let b = (zeta1 * zeta1 + zeta2 * zeta2 + 1.0) * 0.5;
                    let c = zeta2 * zeta2;
                    let t = c / (b + (b * b - c).abs().sqrt());
                    sine = zeta1 / (1.0 - t);
                    cosine = -zeta2 / t;
                    sestpr = (t + 4.0 * eps * eps * norma).sqrt() * absest;
                } else {
                    let b = (zeta2 * zeta2 + zeta1 * zeta1 - 1.0) * 0.5;
                    let c = zeta1 * zeta1;
                    let t = if b >= 0.0 { -c / (b + (b * b + c).sqrt()) } else { b - (b * b + c).sqrt() };
                    sine = -zeta1 / t;
                    cosine = -zeta2 / (1.0 + t);
                    sestpr = (1.0 + t + 4.0 * eps * eps * norma).sqrt() * absest;
                }
                let tmp = (sine * sine + cosine * cosine).sqrt();
                (sestpr, sine / tmp, cosine / tmp)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, Mat};

    /// The 2x2 upper triangular [[a, w], [0, g]] has exactly computable
    /// extreme singular values; one DLAIC1 step from the 1x1 case is exact.
    #[test]
    fn exact_for_two_by_two() {
        let (a, w, g) = (3.0, 1.0, 2.0);
        let m = Mat::from_fn(2, 2, |i, j| [[a, w], [0.0, g]][i][j]);
        let sv = m.singular_values().unwrap();
        let x = col![1.0];
        let (big, s, c) = dlaic1(Extreme::Largest, x.as_ref(), a, col![w].as_ref(), g);
        assert!((big - sv[0]).abs() < 1e-14 * sv[0]);
        assert!((s * s + c * c - 1.0).abs() < 1e-14);
        let (small, s, c) = dlaic1(Extreme::Smallest, x.as_ref(), a, col![w].as_ref(), g);
        assert!((small - sv[1]).abs() < 1e-14 * sv[0]);
        assert!((s * s + c * c - 1.0).abs() < 1e-14);
        let (z, _, _) = dlaic1(Extreme::Smallest, x.as_ref(), 0.0, col![w].as_ref(), g);
        assert_eq!(z, 0.0);
    }
}
