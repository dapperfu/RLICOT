//! MB02UV: LU factorization with complete pivoting and small-pivot perturbation (SSS-MB02UV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// Result of [`mb02uv`]: 0-based row and column interchanges and the
/// Fortran INFO (> 0: the 1-based index of the last pivot that was below
/// `SMIN = max(eps * max|A|, safmin/eps)` and was replaced by `SMIN`).
#[derive(Debug, Clone, PartialEq)]
pub struct Mb02uv {
    pub ipiv: Vec<usize>,
    pub jpiv: Vec<usize>,
    pub info: usize,
}

/// MB02UV: `A = P * L * U * Q` with complete pivoting; `a` is overwritten by
/// `L` (unit diagonal not stored) and `U`. A perturbed (nearly singular)
/// factorization is still usable by [`super::mb02uu`], so INFO > 0 is
/// reported in the result rather than as an error.
pub fn mb02uv(mut a: MatMut<'_, f64>) -> Result<Mb02uv> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let eps = f64::EPSILON * 0.5;
    let smlnum = f64::MIN_POSITIVE / eps;
    let mut ipiv = vec![0; n];
    let mut jpiv = vec![0; n];
    let mut info = 0;
    let mut smin = 0.0;
    for i in 0..n {
        let (mut ipv, mut jpv, mut xmax) = (i, i, 0.0);
        for jp in i..n {
            for ip in i..n {
                if a[(ip, jp)].abs() > xmax {
                    xmax = a[(ip, jp)].abs();
                    ipv = ip;
                    jpv = jp;
                }
            }
        }
        if i == 0 {
            smin = (eps * xmax).max(smlnum);
        }
        if ipv != i {
            for k in 0..n {
                let t = a[(ipv, k)];
                a[(ipv, k)] = a[(i, k)];
                a[(i, k)] = t;
            }
        }
        ipiv[i] = ipv;
        if jpv != i {
            faer::perm::swap_cols_idx(a.as_mut(), i, jpv);
        }
        jpiv[i] = jpv;
        if a[(i, i)].abs() < smin {
            info = i + 1;
            a[(i, i)] = smin;
        }
        if i + 1 < n {
            let r = 1.0 / a[(i, i)];
            for p in i + 1..n {
                a[(p, i)] *= r;
            }
            // Reference: plans/20261219_184953_simd-vectorization.md
            // Rank-1 update as one axpy per contiguous trailing column.
            let lcol: Vec<f64> = (i + 1..n).map(|p| a[(p, i)]).collect();
            for q in i + 1..n {
                let u = a[(i, q)];
                crate::la::simd::with_mat_col(a.as_mut(), q, |x| {
                    crate::la::simd::axpy(-u, &lcol, &mut x[i + 1..]);
                });
            }
        }
    }
    Ok(Mb02uv { ipiv, jpiv, info })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn factors_and_flags_singular() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 10.0]];
        let mut a = a0.clone();
        let f = mb02uv(a.as_mut()).unwrap();
        assert_eq!(f.info, 0);
        let l = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else if i > j { a[(i, j)] } else { 0.0 });
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let mut pa = a0.clone();
        for i in 0..3 {
            for k in 0..3 {
                let t = pa[(f.ipiv[i], k)];
                pa[(f.ipiv[i], k)] = pa[(i, k)];
                pa[(i, k)] = t;
            }
            for k in 0..3 {
                let t = pa[(k, f.jpiv[i])];
                pa[(k, f.jpiv[i])] = pa[(k, i)];
                pa[(k, i)] = t;
            }
        }
        let lu: Mat<f64> = &l * &u;
        for i in 0..3 {
            for j in 0..3 {
                assert!((lu[(i, j)] - pa[(i, j)]).abs() < 1e-13);
            }
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        assert_eq!(mb02uv(s.as_mut()).unwrap().info, 2);
    }
}
