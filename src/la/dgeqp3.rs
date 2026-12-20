//! DGEQP3: QR factorization with column pivoting, `A * P = Q * R`, done by
//! the unblocked DLAQP2 algorithm (same pivots and Householder form as the
//! blocked reference up to rounding). Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::EPS;
use crate::la::dlarfg::dlarfg;
use crate::la::simd::{axpy, dot, with_mat_col};
use faer::MatMut;

/// DGEQP3 with all columns free (JPVT = 0 on entry). On return the upper
/// triangle of `a` holds R and the part below the diagonal the Householder
/// vectors; returns `(jpvt, tau)` with 0-based column indices
/// (`jpvt[j]` = original column moved to position j).
pub fn dgeqp3(mut a: MatMut<'_, f64>) -> (Vec<usize>, Vec<f64>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut jpvt: Vec<usize> = (0..n).collect();
    let mut tau = vec![0.0; k];
    let mut vn1: Vec<f64> = (0..n).map(|j| a.as_ref().col(j).norm_l2()).collect();
    let mut vn2 = vn1.clone();
    let tol3z = EPS.sqrt();
    for i in 0..k {
        let mut pvt = i;
        for j in i + 1..n {
            if vn1[j] > vn1[pvt] {
                pvt = j;
            }
        }
        if pvt != i {
            for r in 0..m {
                let t = a[(r, pvt)];
                a[(r, pvt)] = a[(r, i)];
                a[(r, i)] = t;
            }
            jpvt.swap(pvt, i);
            vn1[pvt] = vn1[i];
            vn2[pvt] = vn2[i];
        }
        let mut alpha = a[(i, i)];
        let t = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, m - i - 1));
        tau[i] = t;
        a[(i, i)] = alpha;
        if i + 1 < n && t != 0.0 {
            // DLARF: apply H(i) to A(i:m, i+1:n) from the left with v(1) = 1.
            // Reference: plans/20261219_184953_simd-vectorization.md
            let v: Vec<f64> = a.as_ref().col(i).iter().skip(i + 1).copied().collect();
            for j in i + 1..n {
                with_mat_col(a.as_mut(), j, |x| {
                    let (head, tail) = x[i..].split_at_mut(1);
                    let s = (head[0] + dot(&v, tail)) * t;
                    head[0] -= s;
                    axpy(-s, &v, tail);
                });
            }
        }
        for j in i + 1..n {
            if vn1[j] != 0.0 {
                let r = a[(i, j)].abs() / vn1[j];
                let temp = (1.0 - r * r).max(0.0);
                let q = vn1[j] / vn2[j];
                if temp * q * q <= tol3z {
                    if i + 1 < m {
                        vn1[j] = a.as_ref().col(j).subrows(i + 1, m - i - 1).norm_l2();
                        vn2[j] = vn1[j];
                    } else {
                        vn1[j] = 0.0;
                        vn2[j] = 0.0;
                    }
                } else {
                    vn1[j] *= temp.sqrt();
                }
            }
        }
    }
    (jpvt, tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn reconstructs_permuted_matrix() {
        let a0 = mat![[1.0, 5.0, 2.0], [2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 1.0, 4.0]];
        let mut a = a0.clone();
        let (jpvt, tau) = dgeqp3(a.as_mut());
        assert_eq!(jpvt[0], 1);
        // Q = H(0) H(1) H(2); check Q * R = A * P column by column.
        let mut qr = Mat::from_fn(4, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        for i in (0..3).rev() {
            for j in 0..3 {
                let mut s = qr[(i, j)];
                for r in i + 1..4 {
                    s += a[(r, i)] * qr[(r, j)];
                }
                s *= tau[i];
                qr[(i, j)] -= s;
                for r in i + 1..4 {
                    qr[(r, j)] -= s * a[(r, i)];
                }
            }
        }
        for j in 0..3 {
            for i in 0..4 {
                assert!((qr[(i, j)] - a0[(i, jpvt[j])]).abs() < 1e-13);
            }
        }
        for i in 0..2 {
            assert!(a[(i, i)].abs() >= a[(i + 1, i + 1)].abs());
        }
    }
}
