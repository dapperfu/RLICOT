//! DSYTRI: inverse of a symmetric indefinite matrix from its DSYTRF factors.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dsymv::dsymv;
use crate::types::Uplo;
use faer::{Col, MatMut};

/// Purpose: DSYTRI: overwrite the `uplo` triangle of `a`, holding the
/// `U D U'` / `L D L'` factors and `ipiv` from
/// [`dsytrf`](crate::la::dsytrf::dsytrf), with the same triangle of inv(A).
/// Returns LAPACK INFO: `Some(i)` (1-based) if `D(i,i)` is exactly zero and
/// the inverse could not be computed (`a` is then unchanged).
/// Rationale: unblocked reference LAPACK DSYTRI, same loop order.
/// Assumptions: `ipiv` is in the 1-based signed LAPACK form of `dsytrf`.
/// Constraints: SB02PD needs the inverse for the matrix sign iteration.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsytri(uplo: Uplo, mut a: MatMut<'_, f64>, ipiv: &[isize]) -> Option<usize> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(ipiv.len(), n);
    let upper = uplo == Uplo::Upper;
    // Singularity check on the 1x1 diagonal blocks.
    let order: Vec<usize> = if upper { (0..n).rev().collect() } else { (0..n).collect() };
    for &i in &order {
        if ipiv[i] > 0 && a[(i, i)] == 0.0 {
            return Some(i + 1);
        }
    }
    // w := -S * w with S the trailing/leading block; returns ddot(w_old, w_new).
    let neg_symv = |a: &mut MatMut<'_, f64>, r0: usize, len: usize, col: usize| -> f64 {
        let w = Col::<f64>::from_fn(len, |i| a[(r0 + i, col)]);
        let mut y = Col::<f64>::zeros(len);
        dsymv(uplo, -1.0, a.as_ref().submatrix(r0, r0, len, len), w.as_ref(), 0.0, y.as_mut());
        let mut d = 0.0;
        for i in 0..len {
            a[(r0 + i, col)] = y[i];
            d += w[i] * y[i];
        }
        d
    };
    if upper {
        let mut k = 0;
        while k < n {
            let kstep;
            if ipiv[k] > 0 {
                a[(k, k)] = 1.0 / a[(k, k)];
                if k > 0 {
                    let d = neg_symv(&mut a, 0, k, k);
                    a[(k, k)] -= d;
                }
                kstep = 1;
            } else {
                let t = a[(k, k + 1)].abs();
                let ak = a[(k, k)] / t;
                let akp1 = a[(k + 1, k + 1)] / t;
                let akkp1 = a[(k, k + 1)] / t;
                let d = t * (ak * akp1 - 1.0);
                a[(k, k)] = akp1 / d;
                a[(k + 1, k + 1)] = ak / d;
                a[(k, k + 1)] = -akkp1 / d;
                if k > 0 {
                    let d1 = neg_symv(&mut a, 0, k, k);
                    a[(k, k)] -= d1;
                    let mut s = 0.0;
                    for i in 0..k {
                        s += a[(i, k)] * a[(i, k + 1)];
                    }
                    a[(k, k + 1)] -= s;
                    let d2 = neg_symv(&mut a, 0, k, k + 1);
                    a[(k + 1, k + 1)] -= d2;
                }
                kstep = 2;
            }
            let kp = ipiv[k].unsigned_abs() - 1;
            if kp != k {
                for i in 0..kp {
                    let t = a[(i, k)];
                    a[(i, k)] = a[(i, kp)];
                    a[(i, kp)] = t;
                }
                for j in kp + 1..k {
                    let t = a[(j, k)];
                    a[(j, k)] = a[(kp, j)];
                    a[(kp, j)] = t;
                }
                let t = a[(k, k)];
                a[(k, k)] = a[(kp, kp)];
                a[(kp, kp)] = t;
                if kstep == 2 {
                    let t = a[(k, k + 1)];
                    a[(k, k + 1)] = a[(kp, k + 1)];
                    a[(kp, k + 1)] = t;
                }
            }
            k += kstep;
        }
    } else {
        let mut k = n as isize - 1;
        while k >= 0 {
            let ku = k as usize;
            let kstep;
            let len = n - ku - 1;
            if ipiv[ku] > 0 {
                a[(ku, ku)] = 1.0 / a[(ku, ku)];
                if len > 0 {
                    let d = neg_symv(&mut a, ku + 1, len, ku);
                    a[(ku, ku)] -= d;
                }
                kstep = 1;
            } else {
                let t = a[(ku, ku - 1)].abs();
                let ak = a[(ku - 1, ku - 1)] / t;
                let akp1 = a[(ku, ku)] / t;
                let akkp1 = a[(ku, ku - 1)] / t;
                let d = t * (ak * akp1 - 1.0);
                a[(ku - 1, ku - 1)] = akp1 / d;
                a[(ku, ku)] = ak / d;
                a[(ku, ku - 1)] = -akkp1 / d;
                if len > 0 {
                    let d1 = neg_symv(&mut a, ku + 1, len, ku);
                    a[(ku, ku)] -= d1;
                    let mut s = 0.0;
                    for i in ku + 1..n {
                        s += a[(i, ku)] * a[(i, ku - 1)];
                    }
                    a[(ku, ku - 1)] -= s;
                    let d2 = neg_symv(&mut a, ku + 1, len, ku - 1);
                    a[(ku - 1, ku - 1)] -= d2;
                }
                kstep = 2;
            }
            let kp = ipiv[ku].unsigned_abs() - 1;
            if kp != ku {
                for i in kp + 1..n {
                    let t = a[(i, ku)];
                    a[(i, ku)] = a[(i, kp)];
                    a[(i, kp)] = t;
                }
                for j in ku + 1..kp {
                    let t = a[(j, ku)];
                    a[(j, ku)] = a[(kp, j)];
                    a[(kp, j)] = t;
                }
                let t = a[(ku, ku)];
                a[(ku, ku)] = a[(kp, kp)];
                a[(kp, kp)] = t;
                if kstep == 2 {
                    let t = a[(ku, ku - 1)];
                    a[(ku, ku - 1)] = a[(kp, ku - 1)];
                    a[(kp, ku - 1)] = t;
                }
            }
            k -= kstep as isize;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dsytrf::dsytrf;
    use faer::{mat, Mat};

    #[test]
    fn inverse_both_triangles() {
        // Indefinite, forces 2x2 pivots (zero diagonal).
        let s = mat![
            [0.0, 2.0, 1.0, -1.0],
            [2.0, 0.0, 3.0, 0.5],
            [1.0, 3.0, 1e-3, 2.0],
            [-1.0, 0.5, 2.0, -4.0]
        ];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let mut f = s.clone();
            let (ipiv, info) = dsytrf(uplo, f.as_mut());
            assert!(info.is_none());
            assert!(dsytri(uplo, f.as_mut(), &ipiv).is_none());
            let inv = Mat::from_fn(4, 4, |i, j| {
                let (r, c) = if (uplo == Uplo::Upper) == (i <= j) { (i, j) } else { (j, i) };
                f[(r, c)]
            });
            let e = &s * &inv - Mat::<f64>::identity(4, 4);
            assert!(e.norm_max() < 1e-12, "{uplo:?}");
        }
    }
}
