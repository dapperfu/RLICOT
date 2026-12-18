//! DLAIC1: one step of incremental condition estimation, ported from
//! reference LAPACK (rank decisions depend on its exact estimates).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColRef;

/// Which extreme singular value DLAIC1 tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extreme {
    /// JOB = 1: largest singular value.
    Max,
    /// JOB = 2: smallest singular value.
    Min,
}

fn sign1(b: f64) -> f64 {
    if b >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// DLAIC1: given `sest` ~ extreme singular value of triangular L with
/// approximate singular vector `x`, estimate it for `[L 0; w^T gamma]`.
/// Returns `(sestpr, s, c)`; the new vector is `[s*x; c]`.
pub fn dlaic1(job: Extreme, x: ColRef<'_, f64>, sest: f64, w: ColRef<'_, f64>, gamma: f64) -> (f64, f64, f64) {
    let eps = f64::EPSILON * 0.5;
    let alpha: f64 = (0..x.nrows()).map(|i| x[i] * w[i]).sum();
    let absalp = alpha.abs();
    let absgam = gamma.abs();
    let absest = sest.abs();
    if job == Extreme::Max {
        if sest == 0.0 {
            let s1 = absgam.max(absalp);
            if s1 == 0.0 {
                return (0.0, 0.0, 1.0);
            }
            let (s, c) = (alpha / s1, gamma / s1);
            let tmp = (s * s + c * c).sqrt();
            return (s1 * tmp, s / tmp, c / tmp);
        } else if absgam <= eps * absest {
            let tmp = absest.max(absalp);
            let (s1, s2) = (absest / tmp, absalp / tmp);
            return (tmp * (s1 * s1 + s2 * s2).sqrt(), 1.0, 0.0);
        } else if absalp <= eps * absest {
            let (s1, s2) = (absgam, absest);
            return if s1 <= s2 { (s2, 1.0, 0.0) } else { (s1, 0.0, 1.0) };
        } else if absest <= eps * absalp || absest <= eps * absgam {
            let (s1, s2) = (absgam, absalp);
            return if s1 <= s2 {
                let tmp = s1 / s2;
                let s = (1.0 + tmp * tmp).sqrt();
                (s2 * s, sign1(alpha) / s, (gamma / s2) / s)
            } else {
                let tmp = s2 / s1;
                let c = (1.0 + tmp * tmp).sqrt();
                (s1 * c, (alpha / s1) / c, sign1(gamma) / c)
            };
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
    } else {
        if sest == 0.0 {
            let (sine, cosine) = if absgam.max(absalp) == 0.0 { (1.0, 0.0) } else { (-gamma, alpha) };
            let s1 = sine.abs().max(cosine.abs());
            let (s, c) = (sine / s1, cosine / s1);
            let tmp = (s * s + c * c).sqrt();
            return (0.0, s / tmp, c / tmp);
        } else if absgam <= eps * absest {
            return (absgam, 0.0, 1.0);
        } else if absalp <= eps * absest {
            let (s1, s2) = (absgam, absest);
            return if s1 <= s2 { (s1, 0.0, 1.0) } else { (s2, 1.0, 0.0) };
        } else if absest <= eps * absalp || absest <= eps * absgam {
            let (s1, s2) = (absgam, absalp);
            return if s1 <= s2 {
                let tmp = s1 / s2;
                let c = (1.0 + tmp * tmp).sqrt();
                (absest * (tmp / c), -(gamma / s2) / c, sign1(alpha) / c)
            } else {
                let tmp = s2 / s1;
                let s = (1.0 + tmp * tmp).sqrt();
                (absest / s, -sign1(gamma) / s, (alpha / s1) / s)
            };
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

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn extends_triangle() {
        // L = [2], extended to [[2, 0], [1, 3]] (lower, w = [1], gamma = 3).
        let x = col![1.0];
        let w = col![1.0];
        let m: faer::Mat<f64> = mat![[2.0, 0.0], [1.0, 3.0]];
        let sv = m.singular_values().unwrap();
        let (smax, s, c) = dlaic1(Extreme::Max, x.as_ref(), 2.0, w.as_ref(), 3.0);
        assert!((smax - sv[0]).abs() < 1e-12);
        assert!((s * s + c * c - 1.0).abs() < 1e-14);
        let (smin, _, _) = dlaic1(Extreme::Min, x.as_ref(), 2.0, w.as_ref(), 3.0);
        assert!((smin - sv[1]).abs() < 1e-12);
    }
}
