//! SB03OU: Cholesky factor of the solution of a stable Lyapunov equation
//! with `A` in real Schur form, from the QR (or RQ) factor of `B` (SSS-SB03OU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03ot::sb03ot;
use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgerqf::dgerqf;
use faer::{MatMut, MatRef};

/// Outputs of [`sb03ou`] besides `U`.
#[derive(Debug, Clone, PartialEq)]
pub struct Sb03ou {
    /// Scale factor `<= 1` of the solution.
    pub scale: f64,
    /// Scalar factors of the QR (RQ when `ltrans`) reflectors left in `b`; length `min(n, m)`.
    pub tau: Vec<f64>,
    /// Fortran INFO = 1: `A` is (nearly) singular or unstable; perturbed values were used.
    pub perturbed: bool,
}

/// SB03OU: compute the upper triangular `U` with `X = op(U)'*op(U)` solving
/// `op(A)'*X + X*op(A) = -scale^2*op(B)'*op(B)` (`discr = false`) or
/// `op(A)'*X*op(A) - X = -scale^2*op(B)'*op(B)` (`discr = true`), with
/// `op(K) = K'` when `ltrans`. `a` (N-by-N) is in real Schur form and stable.
/// `b` is M-by-N (`ltrans = false`) or N-by-M (`ltrans = true`) and is
/// overwritten by its QR (RQ) factorization. `u` (N-by-N) receives `U`; its
/// strict lower triangle is not referenced. When `min(n, m) = 0`, `u` is not set.
///
/// Errors (`Computation`): those of SB03OT (2 unstable, 3 not Schur, 4 real 2-by-2 eigenvalues).
///
/// Purpose: Hammarling's method front end used by SB03OD.
/// Rationale: Same steps as the Fortran: DGEQRF/DGERQF, copy of the triangle,
/// SB03OT, then the sign fix making the diagonal of `U` nonnegative.
/// Constraints: on a SB03OT error `u` holds the partial result, as in the Fortran.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03ou(
    discr: bool,
    ltrans: bool,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
) -> Result<Sb03ou> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let m = if ltrans { b.ncols() } else { b.nrows() };
    if (ltrans && b.nrows() != n) || (!ltrans && b.ncols() != n) {
        return Err(Error::IllegalArgument("B"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    let mn = n.min(m);
    if mn == 0 {
        return Ok(Sb03ou { scale: 1.0, tau: Vec::new(), perturbed: false });
    }
    let tau;
    if ltrans {
        tau = dgerqf(b.as_mut());
        if m >= n {
            for j in 0..n {
                for i in 0..=j {
                    u[(i, j)] = b[(i, m - n + j)];
                }
            }
        } else {
            for i in (0..m).rev() {
                let c = n - m + i;
                for k in 0..=c {
                    u[(k, c)] = b[(k, i)];
                }
            }
            for j in 0..n - m {
                for i in 0..n {
                    u[(i, j)] = 0.0;
                }
            }
        }
    } else {
        tau = dgeqrf(b.as_mut());
        for j in 0..n {
            for i in 0..=j.min(mn - 1) {
                u[(i, j)] = b[(i, j)];
            }
        }
        if m < n {
            for j in m..n {
                for i in m..=j {
                    u[(i, j)] = 0.0;
                }
            }
        }
    }
    let (scale, perturbed) = sb03ot(discr, ltrans, a, u.as_mut())?;
    if ltrans {
        for j in 0..n {
            if u[(j, j)] < 0.0 {
                for i in 0..=j {
                    u[(i, j)] = -u[(i, j)];
                }
            }
        }
    } else {
        let d: Vec<f64> = (0..n).map(|j| u[(j, j)]).collect();
        for j in 0..n {
            for i in 0..=j {
                if d[i] < 0.0 {
                    u[(i, j)] = -u[(i, j)];
                }
            }
        }
    }
    Ok(Sb03ou { scale, tau, perturbed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn continuous_factor() {
        let a = mat![[-1.0, 2.0, 0.5], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]];
        let b0 = mat![[1.0, 2.0, 0.0], [0.5, -1.0, 1.0]];
        for ltrans in [false, true] {
            let mut b = if ltrans { b0.transpose().to_owned() } else { b0.clone() };
            let mut u = Mat::<f64>::zeros(3, 3);
            let r = sb03ou(false, ltrans, a.as_ref(), b.as_mut(), u.as_mut()).unwrap();
            let mut uu = u.clone();
            for j in 0..3 {
                assert!(uu[(j, j)] >= 0.0);
                for i in j + 1..3 {
                    uu[(i, j)] = 0.0;
                }
            }
            let (opa, x): (Mat<f64>, Mat<f64>) = if ltrans {
                (a.transpose().to_owned(), &uu * uu.transpose())
            } else {
                (a.clone(), uu.transpose() * &uu)
            };
            let bb: Mat<f64> = b0.transpose() * &b0;
            let res: Mat<f64> = if ltrans {
                // op(B)'op(B) = B*B' with B = b0' here
                let bt = b0.transpose().to_owned();
                opa.transpose() * &x + &x * &opa + (&bt * bt.transpose()) * (r.scale * r.scale)
            } else {
                opa.transpose() * &x + &x * &opa + bb * (r.scale * r.scale)
            };
            assert!(res.norm_max() < 1e-12, "ltrans={ltrans}");
        }
    }
}
