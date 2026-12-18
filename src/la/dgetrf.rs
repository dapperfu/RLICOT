//! DGETRF / DGETRI: LU factorization with partial pivoting and inverse from it.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use faer::{Mat, MatMut, MatRef};

/// DGETRF (unblocked DGETF2 order): `a = P L U` in place, unit lower L.
/// Returns the 0-based pivot rows `ipiv` (row i swapped with ipiv[i]) and
/// INFO: 0, or k+1 when U(k,k) is the first exactly zero pivot (the
/// factorization is still completed).
pub fn dgetrf(mut a: MatMut<'_, f64>) -> (Vec<usize>, usize) {
    let (m, n) = a.shape();
    let k = m.min(n);
    let mut ipiv = vec![0; k];
    let mut info = 0;
    for j in 0..k {
        let mut p = j;
        for i in j + 1..m {
            if a[(i, j)].abs() > a[(p, j)].abs() {
                p = i;
            }
        }
        ipiv[j] = p;
        if a[(p, j)] != 0.0 {
            if p != j {
                for c in 0..n {
                    let t = a[(p, c)];
                    a[(p, c)] = a[(j, c)];
                    a[(j, c)] = t;
                }
            }
            let piv = a[(j, j)];
            if piv.abs() >= SAFE_MIN {
                let r = 1.0 / piv;
                for i in j + 1..m {
                    a[(i, j)] *= r;
                }
            } else {
                for i in j + 1..m {
                    a[(i, j)] /= piv;
                }
            }
        } else if info == 0 {
            info = j + 1;
        }
        for c in j + 1..n {
            let t = a[(j, c)];
            if t != 0.0 {
                for i in j + 1..m {
                    a[(i, c)] -= a[(i, j)] * t;
                }
            }
        }
    }
    (ipiv, info)
}

/// Solve `op(A) x = b` in place with the factors of [`dgetrf`] for square A.
pub fn dgetrs_col(lu: MatRef<'_, f64>, ipiv: &[usize], trans: bool, x: &mut [f64]) {
    let n = lu.nrows();
    if !trans {
        for (i, &p) in ipiv.iter().enumerate() {
            x.swap(i, p);
        }
        for j in 0..n {
            for i in j + 1..n {
                x[i] -= lu[(i, j)] * x[j];
            }
        }
        for j in (0..n).rev() {
            x[j] /= lu[(j, j)];
            for i in 0..j {
                x[i] -= lu[(i, j)] * x[j];
            }
        }
    } else {
        for j in 0..n {
            let s: f64 = (0..j).map(|i| lu[(i, j)] * x[i]).sum();
            x[j] = (x[j] - s) / lu[(j, j)];
        }
        for j in (0..n).rev() {
            let s: f64 = (j + 1..n).map(|i| lu[(i, j)] * x[i]).sum();
            x[j] -= s;
        }
        for (i, &p) in ipiv.iter().enumerate().rev() {
            x.swap(i, p);
        }
    }
}

/// DGETRI: inverse of square A from its [`dgetrf`] factors (which must be
/// nonsingular). Columns are solved against the identity.
pub fn dgetri(lu: MatRef<'_, f64>, ipiv: &[usize]) -> Mat<f64> {
    let n = lu.nrows();
    let mut inv = Mat::<f64>::zeros(n, n);
    let mut x = vec![0.0; n];
    for j in 0..n {
        x.fill(0.0);
        x[j] = 1.0;
        dgetrs_col(lu, ipiv, false, &mut x);
        for i in 0..n {
            inv[(i, j)] = x[i];
        }
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn factor_and_invert() {
        let a = mat![[1.0, 2.0, 0.0], [4.0, 1.0, 1.0], [2.0, 0.0, 3.0]];
        let mut lu = a.clone();
        let (ipiv, info) = dgetrf(lu.as_mut());
        assert_eq!(info, 0);
        assert_eq!(ipiv[0], 1);
        let inv = dgetri(lu.as_ref(), &ipiv);
        let p = &a * &inv;
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        let mut x = vec![1.0, 2.0, 3.0];
        dgetrs_col(lu.as_ref(), &ipiv, true, &mut x);
        let r: Vec<f64> = (0..3).map(|j| (0..3).map(|i| a[(i, j)] * x[i]).sum()).collect();
        for (k, v) in r.iter().enumerate() {
            assert!((v - (k + 1) as f64).abs() < 1e-14);
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dgetrf(s.as_mut()).1, 2);
    }
}
