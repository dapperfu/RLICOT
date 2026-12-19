//! DSYTRF: Bunch-Kaufman factorization of a symmetric indefinite matrix,
//! ported from reference LAPACK DSYTF2 (the unblocked form of DSYTRF).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::MatMut;

/// Index of the largest absolute value among `v` (first one on ties).
fn iamax(v: impl Iterator<Item = f64>) -> (usize, f64) {
    let mut best = (0, -1.0);
    for (i, x) in v.enumerate() {
        if x.abs() > best.1 {
            best = (i, x.abs());
        }
    }
    best
}

/// DSYTRF: factor the symmetric `a` (its `uplo` triangle) as `U D U'` or
/// `L D L'` in place, D block diagonal with 1x1 and 2x2 blocks. Returns the
/// pivot array in LAPACK form (1-based; `ipiv[k] = -p` on both rows of a
/// 2x2 block) and LAPACK INFO: `Some(i)` (1-based) if `D(i,i)` is exactly
/// zero; the factorization is then complete but D is singular.
/// Purpose: SB02ND falls back to UdU'/LdL' when R is not positive definite and its output form is documented.
/// Rationale: DSYTF2 is ported; blocked DSYTRF gives the same factorization up to rounding.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsytrf(uplo: Uplo, mut a: MatMut<'_, f64>) -> (Vec<isize>, Option<usize>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    let alpha = (1.0 + 17f64.sqrt()) / 8.0;
    let mut ipiv = vec![0isize; n];
    let mut info = None;
    // 1-based accessor.
    macro_rules! at {
        ($i:expr, $j:expr) => {
            a[($i - 1, $j - 1)]
        };
    }
    if uplo == Uplo::Upper {
        let mut k = n;
        while k >= 1 {
            let mut kstep = 1;
            let absakk = at!(k, k).abs();
            let (imax, colmax) = if k > 1 {
                let (i, v) = iamax((1..k).map(|i| at!(i, k)));
                (i + 1, v)
            } else {
                (0, 0.0)
            };
            let kp;
            if absakk.max(colmax) == 0.0 || absakk.is_nan() {
                if info.is_none() {
                    info = Some(k);
                }
                kp = k;
            } else {
                if absakk >= alpha * colmax {
                    kp = k;
                } else {
                    let (_, mut rowmax) = iamax((imax + 1..=k).map(|j| at!(imax, j)));
                    if imax > 1 {
                        let (_, v) = iamax((1..imax).map(|i| at!(i, imax)));
                        rowmax = rowmax.max(v);
                    }
                    if absakk >= alpha * colmax * (colmax / rowmax) {
                        kp = k;
                    } else if at!(imax, imax).abs() >= alpha * rowmax {
                        kp = imax;
                    } else {
                        kp = imax;
                        kstep = 2;
                    }
                }
                let kk = k + 1 - kstep;
                if kp != kk {
                    for i in 1..kp {
                        let t = at!(i, kk);
                        at!(i, kk) = at!(i, kp);
                        at!(i, kp) = t;
                    }
                    for j in kp + 1..kk {
                        let t = at!(j, kk);
                        at!(j, kk) = at!(kp, j);
                        at!(kp, j) = t;
                    }
                    let t = at!(kk, kk);
                    at!(kk, kk) = at!(kp, kp);
                    at!(kp, kp) = t;
                    if kstep == 2 {
                        let t = at!(k - 1, k);
                        at!(k - 1, k) = at!(kp, k);
                        at!(kp, k) = t;
                    }
                }
                if kstep == 1 {
                    let r1 = 1.0 / at!(k, k);
                    for j in 1..k {
                        let xj = at!(j, k);
                        for i in 1..=j {
                            at!(i, j) -= r1 * at!(i, k) * xj;
                        }
                    }
                    for i in 1..k {
                        at!(i, k) *= r1;
                    }
                } else if k > 2 {
                    let mut d12 = at!(k - 1, k);
                    let d22 = at!(k - 1, k - 1) / d12;
                    let d11 = at!(k, k) / d12;
                    let t = 1.0 / (d11 * d22 - 1.0);
                    d12 = t / d12;
                    for j in (1..=k - 2).rev() {
                        let wkm1 = d12 * (d11 * at!(j, k - 1) - at!(j, k));
                        let wk = d12 * (d22 * at!(j, k) - at!(j, k - 1));
                        for i in (1..=j).rev() {
                            at!(i, j) = at!(i, j) - at!(i, k) * wk - at!(i, k - 1) * wkm1;
                        }
                        at!(j, k) = wk;
                        at!(j, k - 1) = wkm1;
                    }
                }
            }
            if kstep == 1 {
                ipiv[k - 1] = kp as isize;
            } else {
                ipiv[k - 1] = -(kp as isize);
                ipiv[k - 2] = -(kp as isize);
            }
            k -= kstep;
        }
    } else {
        let mut k = 1;
        while k <= n {
            let mut kstep = 1;
            let absakk = at!(k, k).abs();
            let (imax, colmax) = if k < n {
                let (i, v) = iamax((k + 1..=n).map(|i| at!(i, k)));
                (k + 1 + i, v)
            } else {
                (0, 0.0)
            };
            let kp;
            if absakk.max(colmax) == 0.0 || absakk.is_nan() {
                if info.is_none() {
                    info = Some(k);
                }
                kp = k;
            } else {
                if absakk >= alpha * colmax {
                    kp = k;
                } else {
                    let (_, mut rowmax) = iamax((k..imax).map(|j| at!(imax, j)));
                    if imax < n {
                        let (_, v) = iamax((imax + 1..=n).map(|i| at!(i, imax)));
                        rowmax = rowmax.max(v);
                    }
                    if absakk >= alpha * colmax * (colmax / rowmax) {
                        kp = k;
                    } else if at!(imax, imax).abs() >= alpha * rowmax {
                        kp = imax;
                    } else {
                        kp = imax;
                        kstep = 2;
                    }
                }
                let kk = k + kstep - 1;
                if kp != kk {
                    for i in kp + 1..=n {
                        let t = at!(i, kk);
                        at!(i, kk) = at!(i, kp);
                        at!(i, kp) = t;
                    }
                    for j in kk + 1..kp {
                        let t = at!(j, kk);
                        at!(j, kk) = at!(kp, j);
                        at!(kp, j) = t;
                    }
                    let t = at!(kk, kk);
                    at!(kk, kk) = at!(kp, kp);
                    at!(kp, kp) = t;
                    if kstep == 2 {
                        let t = at!(k + 1, k);
                        at!(k + 1, k) = at!(kp, k);
                        at!(kp, k) = t;
                    }
                }
                if kstep == 1 {
                    if k < n {
                        let d11 = 1.0 / at!(k, k);
                        for j in k + 1..=n {
                            let xj = at!(j, k);
                            for i in j..=n {
                                at!(i, j) -= d11 * at!(i, k) * xj;
                            }
                        }
                        for i in k + 1..=n {
                            at!(i, k) *= d11;
                        }
                    }
                } else if k + 1 < n {
                    let mut d21 = at!(k + 1, k);
                    let d11 = at!(k + 1, k + 1) / d21;
                    let d22 = at!(k, k) / d21;
                    let t = 1.0 / (d11 * d22 - 1.0);
                    d21 = t / d21;
                    for j in k + 2..=n {
                        let wk = d21 * (d11 * at!(j, k) - at!(j, k + 1));
                        let wkp1 = d21 * (d22 * at!(j, k + 1) - at!(j, k));
                        for i in j..=n {
                            at!(i, j) = at!(i, j) - at!(i, k) * wk - at!(i, k + 1) * wkp1;
                        }
                        at!(j, k) = wk;
                        at!(j, k + 1) = wkp1;
                    }
                }
            }
            if kstep == 1 {
                ipiv[k - 1] = kp as isize;
            } else {
                ipiv[k - 1] = -(kp as isize);
                ipiv[k] = -(kp as isize);
            }
            k += kstep;
        }
    }
    (ipiv, info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// Rebuild A from the factorization (LAPACK storage).
    fn rebuild(uplo: Uplo, f: &Mat<f64>, ipiv: &[isize]) -> Mat<f64> {
        let n = f.nrows();
        let mut a = Mat::<f64>::identity(n, n); // accumulates M with A = M D M'
        let mut d = Mat::<f64>::zeros(n, n);
        // Apply as in LAPACK: A = P(n) U(n) ... P(1) U(1) D (...)'.
        let mut blocks = vec![];
        if uplo == Uplo::Upper {
            let mut k = n;
            while k >= 1 {
                let s = if ipiv[k - 1] > 0 { 1 } else { 2 };
                blocks.push((k + 1 - s, s, ipiv[k - 1].unsigned_abs()));
                k -= s;
            }
        } else {
            let mut k = 1;
            while k <= n {
                let s = if ipiv[k - 1] > 0 { 1 } else { 2 };
                blocks.push((k, s, ipiv[k - 1].unsigned_abs()));
                k += s;
            }
        }
        for &(k0, s, kp) in &blocks {
            // Elementary factor.
            let mut e = Mat::<f64>::identity(n, n);
            for c in k0..k0 + s {
                for r in 1..=n {
                    let inblock = r >= k0 && r < k0 + s;
                    let off = if uplo == Uplo::Upper { r < k0 } else { r >= k0 + s };
                    if off {
                        e[(r - 1, c - 1)] = f[(r - 1, c - 1)];
                    }
                    if inblock {
                        let (i, j) = if uplo == Uplo::Upper { (r.min(c), r.max(c)) } else { (r.max(c), r.min(c)) };
                        d[(r - 1, c - 1)] = f[(i - 1, j - 1)];
                    }
                }
            }
            let mut p = Mat::<f64>::identity(n, n);
            let kk = if uplo == Uplo::Upper { k0 } else { k0 + s - 1 };
            if kp != kk {
                p[(kp - 1, kp - 1)] = 0.0;
                p[(kk - 1, kk - 1)] = 0.0;
                p[(kp - 1, kk - 1)] = 1.0;
                p[(kk - 1, kp - 1)] = 1.0;
            }
            a = a * p * e;
        }
        &a * &d * a.transpose()
    }

    #[test]
    fn reconstructs_indefinite() {
        let full = mat![
            [0.0, 1.0, 2.0, -1.0],
            [1.0, 0.0, 3.0, 0.5],
            [2.0, 3.0, -1.0, 1.0],
            [-1.0, 0.5, 1.0, 0.1]
        ];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let mut f = full.clone();
            let (ipiv, info) = dsytrf(uplo, f.as_mut());
            assert_eq!(info, None);
            assert!(ipiv.iter().any(|&p| p < 0), "{uplo:?} expected a 2x2 pivot");
            let r = rebuild(uplo, &f, &ipiv);
            assert!((r - &full).norm_max() < 1e-12, "{uplo:?}");
        }
    }

    #[test]
    fn singular_reports_info() {
        let mut f = Mat::<f64>::zeros(2, 2);
        let (_, info) = dsytrf(Uplo::Lower, f.as_mut());
        assert_eq!(info, Some(1));
    }
}
