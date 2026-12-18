//! MD03BX: QR factorization with column pivoting of a Jacobian, Q'e, column
//! norms of J and the scaled gradient norm (SSS-MD03BX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqp3::dgeqp3;
use crate::la::dormqr::dormqr;
use crate::types::{Side, Trans};
use faer::{ColMut, Mat, MatRef};

/// Results of [`md03bx`].
#[derive(Debug, Clone, PartialEq)]
pub struct Md03bxOut {
    /// n-by-n upper triangular R of `J * P = Q * R` (zeros below the diagonal).
    pub r: Mat<f64>,
    /// 0-based pivots: column j of `J * P` is column `ipvt[j]` of J.
    pub ipvt: Vec<usize>,
    /// Euclidean norms of the columns of J, in the original order.
    pub jnorms: Vec<f64>,
    /// 1-norm of the scaled gradient `J'e / fnorm` (each entry over its column norm).
    pub gnorm: f64,
}

/// Purpose: Compute the pivoted QR of the m-by-n (m >= n) Jacobian `j`,
/// overwrite `e` by `Q' * e`, and return R, pivots, column norms and the
/// gradient norm used by the MD03BD convergence test. `fnorm` is the norm of e.
/// Reference: Req: SSS-MD03BX, plans/20261218_173616_complete-slicot-port.md
pub fn md03bx(fnorm: f64, j: MatRef<'_, f64>, mut e: ColMut<'_, f64>) -> Result<Md03bxOut> {
    let (m, n) = (j.nrows(), j.ncols());
    if m < n {
        return Err(Error::IllegalArgument("N"));
    }
    if !(fnorm >= 0.0) {
        return Err(Error::IllegalArgument("FNORM"));
    }
    if e.nrows() != m {
        return Err(Error::IllegalArgument("E"));
    }
    let mut gnorm = 0.0;
    if n == 0 {
        return Ok(Md03bxOut { r: Mat::zeros(0, 0), ipvt: vec![], jnorms: vec![], gnorm });
    }
    if m == 1 {
        if fnorm * j[(0, 0)] != 0.0 {
            gnorm = (e[0] / fnorm).abs();
        }
        return Ok(Md03bxOut {
            r: Mat::from_fn(1, 1, |_, _| j[(0, 0)]),
            ipvt: vec![0],
            jnorms: vec![j[(0, 0)].abs()],
            gnorm,
        });
    }
    let mut a = j.to_owned();
    let (ipvt, tau) = dgeqp3(a.as_mut());
    dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, e.as_mut().as_mat_mut());
    let r = Mat::from_fn(n, n, |i, k| if i <= k { a[(i, k)] } else { 0.0 });
    let mut jnorms = vec![0.0; n];
    for i in 0..n {
        let l = ipvt[i];
        let col = r.col(i).subrows(0, i + 1);
        jnorms[l] = col.norm_l2();
        if fnorm != 0.0 && jnorms[l] != 0.0 {
            let mut sum = 0.0;
            for k in 0..=i {
                sum += col[k] * e[k];
            }
            sum /= fnorm;
            gnorm = f64::max(gnorm, (sum / jnorms[l]).abs());
        }
    }
    Ok(Md03bxOut { r, ipvt, jnorms, gnorm })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn factors_and_gradient() {
        let j = mat![[1.0, 4.0], [2.0, 0.0], [2.0, 3.0]];
        let mut e = col![1.0, 2.0, 2.0];
        let fnorm = 3.0;
        let out = md03bx(fnorm, j.as_ref(), e.as_mut()).unwrap();
        assert_eq!(out.ipvt, vec![1, 0]);
        assert!((out.jnorms[0] - 3.0).abs() < 1e-14);
        assert!((out.jnorms[1] - 5.0).abs() < 1e-14);
        // gradient J'e = [9, 10]; scaled: max(9/3/3, 10/3/5) = 1.
        assert!((out.gnorm - 1.0).abs() < 1e-14);
        // ||Q'e|| preserved and R'R = P'J'JP.
        assert!((e.norm_l2() - 3.0).abs() < 1e-14);
        let rtr = out.r.transpose() * &out.r;
        assert!((rtr[(0, 0)] - 25.0).abs() < 1e-13 && (rtr[(0, 1)] - 10.0).abs() < 1e-13);
        let mut e1 = col![-2.0];
        let o1 = md03bx(2.0, mat![[3.0]].as_ref(), e1.as_mut()).unwrap();
        assert_eq!((o1.gnorm, o1.jnorms[0]), (1.0, 3.0));
        assert!(md03bx(-1.0, j.as_ref(), e.as_mut()).is_err());
        assert!(md03bx(1.0, j.transpose(), e.as_mut()).is_err());
    }
}
