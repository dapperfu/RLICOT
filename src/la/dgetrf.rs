//! DGETRF: LU factorization with partial pivoting (unblocked DGETF2 order).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatMut;

/// DGETRF: `A = P L U` for an `m`-by-`n` matrix, overwriting `a` with `L`
/// (unit diagonal not stored) and `U`. Returns 0-based row interchanges
/// (`min(m, n)` entries) and the LAPACK INFO: 0, or the 1-based index of
/// the first exactly zero `U(i,i)` (the factorization is still completed).
pub fn dgetrf(mut a: MatMut<'_, f64>) -> (Vec<usize>, usize) {
    let (m, n) = (a.nrows(), a.ncols());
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
            let r = 1.0 / a[(j, j)];
            for i in j + 1..m {
                a[(i, j)] *= r;
            }
        } else if info == 0 {
            info = j + 1;
        }
        for c in j + 1..n {
            let u = a[(j, c)];
            for i in j + 1..m {
                let l = a[(i, j)];
                a[(i, c)] -= l * u;
            }
        }
    }
    (ipiv, info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn reconstructs() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut a = a0.clone();
        let (ipiv, info) = dgetrf(a.as_mut());
        assert_eq!(info, 0);
        let l = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else if i > j { a[(i, j)] } else { 0.0 });
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let mut lu: Mat<f64> = &l * &u;
        for j in (0..3).rev() {
            for c in 0..3 {
                let t = lu[(ipiv[j], c)];
                lu[(ipiv[j], c)] = lu[(j, c)];
                lu[(j, c)] = t;
            }
        }
        assert!((&lu - &a0).norm_max() < 1e-13);
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dgetrf(s.as_mut()).1, 2);
    }
}
