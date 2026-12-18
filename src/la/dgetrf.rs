//! DGETRF: LU factorization with partial pivoting (DGETF2 elimination order).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use faer::MatMut;

/// DGETRF: `a = P L U` in place (unit `L` below the diagonal, `U` on and
/// above). Returns the 0-based pivot rows `ipiv` (row `i` was swapped with
/// `ipiv[i]`) and the 1-based index of the first zero pivot, if any (INFO > 0;
/// the factorization is still completed).
pub fn dgetrf(mut a: MatMut<'_, f64>) -> (Vec<usize>, Option<usize>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut ipiv = vec![0; k];
    let mut info = None;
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
            let d = a[(j, j)];
            if d.abs() >= SAFE_MIN {
                let r = 1.0 / d;
                for i in j + 1..m {
                    a[(i, j)] *= r;
                }
            } else {
                for i in j + 1..m {
                    a[(i, j)] /= d;
                }
            }
        } else if info.is_none() {
            info = Some(j + 1);
        }
        for c in j + 1..n {
            let u = a[(j, c)];
            if u != 0.0 {
                for i in j + 1..m {
                    let l = a[(i, j)];
                    a[(i, c)] -= l * u;
                }
            }
        }
    }
    (ipiv, info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn pivots() {
        let mut a = mat![[1.0, 2.0], [4.0, 3.0]];
        let (p, info) = dgetrf(a.as_mut());
        assert_eq!((p, info), (vec![1, 1], None));
        assert_eq!(a, mat![[4.0, 3.0], [0.25, 1.25]]);
        let mut s = mat![[0.0, 1.0], [0.0, 2.0]];
        assert_eq!(dgetrf(s.as_mut()).1, Some(1));
    }
}
