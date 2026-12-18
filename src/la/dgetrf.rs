//! DGETRF: LU factorization with partial pivoting.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use faer::MatMut;

/// Purpose: DGETRF: `a = P L U` in place (unit L below the diagonal, U on and
/// above). Returns the 0-based pivots (row i was swapped with `ipiv[i]`) and
/// INFO: `Some(i)` (1-based) when U(i,i) is exactly zero; the factorization is
/// still completed, as in LAPACK.
/// Rationale: Pivots are chosen as LAPACK's IDAMAX (first entry of largest
/// magnitude) so factors and pivots match the reference.
/// Reference: plans/20261218_173616_complete-slicot-port.md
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
        } else if info.is_none() {
            info = Some(j + 1);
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
    use faer::mat;

    #[test]
    fn factors_with_pivoting() {
        let mut a = mat![[1.0, 2.0], [4.0, 3.0]];
        let (ipiv, info) = dgetrf(a.as_mut());
        assert_eq!(ipiv, vec![1, 1]);
        assert_eq!(info, None);
        assert!((&a - mat![[4.0, 3.0], [0.25, 1.25]]).norm_max() < 1e-15);
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(dgetrf(s.as_mut()).1, Some(2));
    }
}
