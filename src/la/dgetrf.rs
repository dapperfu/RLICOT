//! DGETRF: LU factorization with partial pivoting, `A = P*L*U`.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatMut;

/// DGETRF: overwrite `m x n` `a` with its LU factors (unit lower `L` below the
/// diagonal, `U` on and above it) and return the 0-based pivot rows `ipiv`
/// (row `i` was interchanged with row `ipiv[i]`) and LAPACK's INFO: 0, or the
/// 1-based index of the first exactly zero pivot (the factorization is still
/// completed, as in LAPACK). The pivot is the first entry of largest magnitude.
pub fn dgetrf(mut a: MatMut<'_, f64>) -> (Vec<usize>, usize) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut ipiv = Vec::with_capacity(k);
    let mut info = 0;
    for j in 0..k {
        let mut p = j;
        for i in j + 1..m {
            if a[(i, j)].abs() > a[(p, j)].abs() {
                p = i;
            }
        }
        ipiv.push(p);
        if a[(p, j)] != 0.0 {
            if p != j {
                for c in 0..n {
                    let t = a[(j, c)];
                    a[(j, c)] = a[(p, c)];
                    a[(p, c)] = t;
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
            let t = a[(j, c)];
            if t != 0.0 {
                for i in j + 1..m {
                    let l = a[(i, j)];
                    a[(i, c)] -= l * t;
                }
            }
        }
    }
    (ipiv, info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Mat, mat};

    #[test]
    fn factors() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut a = a0.clone();
        let (ipiv, info) = dgetrf(a.as_mut());
        assert_eq!((info, ipiv[0]), (0, 2));
        let l = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else if i > j { a[(i, j)] } else { 0.0 });
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let mut pa = a0.clone();
        for (i, &p) in ipiv.iter().enumerate() {
            for c in 0..3 {
                let t = pa[(i, c)];
                pa[(i, c)] = pa[(p, c)];
                pa[(p, c)] = t;
            }
        }
        let lu = &l * &u;
        for i in 0..3 {
            for j in 0..3 {
                assert!((lu[(i, j)] - pa[(i, j)]).abs() < 1e-13);
            }
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dgetrf(s.as_mut()).1, 2);
    }
}
