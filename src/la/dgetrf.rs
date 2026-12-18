//! DGETRF: LU factorization with partial pivoting in LAPACK storage
//! (unit L below the diagonal, U on and above, row interchanges in IPIV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatMut;

/// DGETRF: factor `a = P * L * U` in place. Returns `(ipiv, info)`: `ipiv[i]`
/// is the 0-based row swapped with row `i`, and `info` is 0, or `k + 1` when
/// `U[k][k]` is the first exactly zero pivot (the factorization is completed).
/// Rationale: written out rather than taken from faer so the pivots and the
/// packed L\U layout are those SLICOT callers (MA02GD, DTRSM on DR) expect;
/// the pivot is the first entry of largest magnitude, as IDAMAX picks it.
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
                    let t = a[(j, c)];
                    a[(j, c)] = a[(p, c)];
                    a[(p, c)] = t;
                }
            }
            let piv = a[(j, j)];
            if piv.abs() >= f64::MIN_POSITIVE {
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

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn reconstructs() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut lu = a.clone();
        let (ipiv, info) = dgetrf(lu.as_mut());
        assert_eq!((ipiv.clone(), info), (vec![2, 2, 2], 0));
        let l = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else if i > j { lu[(i, j)] } else { 0.0 });
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { lu[(i, j)] } else { 0.0 });
        let mut pa = a.clone();
        for (i, &p) in ipiv.iter().enumerate() {
            for c in 0..3 {
                let t = pa[(i, c)];
                pa[(i, c)] = pa[(p, c)];
                pa[(p, c)] = t;
            }
        }
        let r: Mat<f64> = &l * &u - &pa;
        assert!(r.norm_max() < 1e-14);
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dgetrf(s.as_mut()).1, 2);
    }
}
