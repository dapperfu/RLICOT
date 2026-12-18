//! DLAIC1: one step of incremental condition estimation (reference LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::EPS;
use crate::la::level1::ddot;
use faer::ColRef;

/// Which singular value DLAIC1 tracks (Fortran JOB = 1 or 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcJob {
    Largest,
    Smallest,
}

fn sign1(x: f64) -> f64 {
    if x.is_sign_negative() { -1.0 } else { 1.0 }
}

/// DLAIC1: given `sest`, an estimate of the largest/smallest singular value
/// of lower triangular `L` with approximate singular vector `x`, returns
/// `(sestpr, s, c)` so that `[s*x; c]` is an approximate singular vector of
/// `[L 0; w^T gamma]` with estimate `sestpr`.
pub fn dlaic1(job: IcJob, x: ColRef<'_, f64>, sest: f64, w: ColRef<'_, f64>, gamma: f64) -> (f64, f64, f64) {
    let eps = EPS;
    let alpha = ddot(x, w);
    let absalp = alpha.abs();
    let absgam = gamma.abs();
    let absest = sest.abs();
    match job {
        IcJob::Largest => {
            if sest == 0.0 {
                let s1 = absgam.max(absalp);
                if s1 == 0.0 {
                    return (0.0, 0.0, 1.0);
                }
                let (s, c) = (alpha / s1, gamma / s1);
                let tmp = (s * s + c * c).sqrt();
                return (s1 * tmp, s / tmp, c / tmp);
            }
            if absgam <= eps * absest {
                let tmp = absest.max(absalp);
                let (s1, s2) = (absest / tmp, absalp / tmp);
                return (tmp * (s1 * s1 + s2 * s2).sqrt(), 1.0, 0.0);
            }
            if absalp <= eps * absest {
                return if absgam <= absest { (absest, 1.0, 0.0) } else { (absgam, 0.0, 1.0) };
            }
            if absest <= eps * absalp || absest <= eps * absgam {
                let (s1, s2) = (absgam, absalp);
                if s1 <= s2 {
                    let tmp = s1 / s2;
                    let s = (1.0 + tmp * tmp).sqrt();
                    return (s2 * s, sign1(alpha) / s, (gamma / s2) / s);
                }
                let tmp = s2 / s1;
                let c = (1.0 + tmp * tmp).sqrt();
                return (s1 * c, (alpha / s1) / c, sign1(gamma) / c);
            }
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
        IcJob::Smallest => {
            if sest == 0.0 {
                let (sine, cosine) = if absgam.max(absalp) == 0.0 { (1.0, 0.0) } else { (-gamma, alpha) };
                let s1 = sine.abs().max(cosine.abs());
                let (s, c) = (sine / s1, cosine / s1);
                let tmp = (s * s + c * c).sqrt();
                return (0.0, s / tmp, c / tmp);
            }
            if absgam <= eps * absest {
                return (absgam, 0.0, 1.0);
            }
            if absalp <= eps * absest {
                return if absgam <= absest { (absgam, 0.0, 1.0) } else { (absest, 1.0, 0.0) };
            }
            if absest <= eps * absalp || absest <= eps * absgam {
                let (s1, s2) = (absgam, absalp);
                if s1 <= s2 {
                    let tmp = s1 / s2;
                    let c = (1.0 + tmp * tmp).sqrt();
                    return (absest * (tmp / c), -(gamma / s2) / c, sign1(alpha) / c);
                }
                let tmp = s2 / s1;
                let s = (1.0 + tmp * tmp).sqrt();
                return (absest / s, -sign1(gamma) / s, (alpha / s1) / s);
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn two_by_two_is_exact() {
        // L = [3 0; 1 2]: from the 1x1 estimate sest = 3, x = [1], one step
        // gives the exact extreme singular values of L.
        let l = mat![[3.0, 0.0], [1.0, 2.0]];
        let mut sv: Vec<f64> = l.singular_values().unwrap();
        sv.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let x = col![1.0];
        let w = col![1.0];
        let (smax, s, c) = dlaic1(IcJob::Largest, x.as_ref(), 3.0, w.as_ref(), 2.0);
        assert!((smax - sv[1]).abs() < 1e-13);
        assert!((s * s + c * c - 1.0).abs() < 1e-14);
        let (smin, s, c) = dlaic1(IcJob::Smallest, x.as_ref(), 3.0, w.as_ref(), 2.0);
        assert!((smin - sv[0]).abs() < 1e-13);
        // |L [s; c]| = smin, as DLAIC1 defines the vector.
        let y: Mat<f64> = &l * mat![[s], [c]];
        assert!((y.norm_l2() - smin).abs() < 1e-13);
    }
}
