//! SB03OR: quasi-triangular Sylvester equations `op(S)'*X + X*op(A) = scale*C`
//! or `op(S)'*X*op(A) - X = scale*C` with `A` of order 1 or 2 (SSS-SB03OR).
//! Reference: Req: SSS-SB03OR, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlasy2::dlasy2;
use crate::s::sb04::sb04px;
use faer::{Mat, MatMut, MatRef};

/// SB03OR: solve `op(S)'*X + X*op(A) = scale*C` (`discr = false`) or
/// `op(S)'*X*op(A) - X = scale*C` (`discr = true`), with `op(K) = K'` when
/// `ltrans`. `S` is N-by-N upper quasi-triangular in Schur canonical form
/// (entries below the subdiagonal are not referenced), `A` is M-by-M with
/// M = 1 or 2, and `X` (N-by-M) overwrites `C`.
///
/// Returns `(scale, perturbed)`; `perturbed` is Fortran INFO = 1 (`S` and
/// `-A` have close eigenvalues, or reciprocal ones for `discr`; perturbed
/// values were used).
///
/// Purpose: service routine for the Cholesky-factor Lyapunov solver SB03OT.
/// Rationale: Block back substitution ported faithfully with the same small solvers (DLASY2, SB04PX).
/// Reference: Req: SSS-SB03OR, plans/20261218_173616_complete-slicot-port.md
pub fn sb03or(discr: bool, ltrans: bool, s: MatRef<'_, f64>, a: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<(f64, bool)> {
    let n = s.nrows();
    let m = a.nrows();
    if s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if !(m == 1 || m == 2) || a.ncols() != m {
        return Err(Error::IllegalArgument("M"));
    }
    if c.nrows() != n || c.ncols() != m {
        return Err(Error::IllegalArgument("C"));
    }
    let mut scale = 1.0;
    let mut perturbed = false;
    if n == 0 {
        return Ok((scale, perturbed));
    }
    let at = a.transpose().to_owned();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && s[(i + 1, i)] != 0.0 {
            blocks.push((i, i + 1));
            i += 2;
        } else {
            blocks.push((i, i));
            i += 1;
        }
    }
    if ltrans {
        blocks.reverse();
    }
    for (l1, l2) in blocks {
        let dl = l2 - l1 + 1;
        // g[(i, j)]: the sum part R(L) for row l1+i, column j (before A').
        let mut g = Mat::<f64>::zeros(dl, m);
        for ii in 0..dl {
            for j in 0..m {
                let mut r = 0.0;
                if ltrans {
                    for p in l2 + 1..n {
                        r += s[(l1 + ii, p)] * c[(p, j)];
                    }
                } else {
                    for p in 0..l1 {
                        r += c[(p, j)] * s[(p, l1 + ii)];
                    }
                }
                g[(ii, j)] = r;
            }
        }
        // vec in row form (dl x m): C(L) - R(L), times op(A) for discr.
        let mut v = Mat::<f64>::zeros(dl, m);
        for ii in 0..dl {
            for j in 0..m {
                let rhs = if discr {
                    let mut t = 0.0;
                    for p in 0..m {
                        t += g[(ii, p)] * if ltrans { at[(p, j)] } else { a[(p, j)] };
                    }
                    -t
                } else {
                    -g[(ii, j)]
                };
                v[(ii, j)] = c[(l1 + ii, j)] + rhs;
            }
        }
        let sll = s.submatrix(l1, l1, dl, dl);
        // Solution in row form (dl x m).
        let (x, scaloc, pert) = if ltrans {
            if discr {
                let mut x = Mat::<f64>::zeros(dl, m);
                let r = sb04px(false, false, -1, sll, at.as_ref(), v.as_ref(), x.as_mut())?;
                (x, r.scale, r.perturbed)
            } else {
                let r = dlasy2(false, false, 1, sll, at.as_ref(), v.as_ref());
                (r.x, r.scale, r.perturbed)
            }
        } else {
            let vt = v.transpose().to_owned();
            let (xt, sc, p) = if discr {
                let mut x = Mat::<f64>::zeros(m, dl);
                let r = sb04px(false, false, -1, at.as_ref(), sll, vt.as_ref(), x.as_mut())?;
                (x, r.scale, r.perturbed)
            } else {
                let r = dlasy2(false, false, 1, at.as_ref(), sll, vt.as_ref());
                (r.x, r.scale, r.perturbed)
            };
            (xt.transpose().to_owned(), sc, p)
        };
        perturbed |= pert;
        if scaloc != 1.0 {
            for j in 0..m {
                for i in 0..n {
                    c[(i, j)] *= scaloc;
                }
            }
            scale *= scaloc;
        }
        for ii in 0..dl {
            for j in 0..m {
                c[(l1 + ii, j)] = x[(ii, j)];
            }
        }
    }
    Ok((scale, perturbed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residuals() {
        let s = mat![
            [-1.0, 0.3, -0.2, 0.5, 0.1],
            [0.0, -0.6, 0.5, 0.2, -0.3],
            [0.0, -0.4, -0.6, 0.6, 0.2],
            [0.0, 0.0, 0.0, -0.5, 0.9],
            [0.0, 0.0, 0.0, 0.0, 0.3],
        ];
        let a2 = mat![[-0.7, 0.4], [-0.2, -0.5]];
        let a1 = mat![[-0.8]];
        for a in [&a2, &a1] {
            let m = a.nrows();
            let c0 = Mat::from_fn(5, m, |i, j| (i as f64) - 2.0 * j as f64 + 0.5);
            for discr in [false, true] {
                for lt in [false, true] {
                    let mut c = c0.clone();
                    let (sc, p) = sb03or(discr, lt, s.as_ref(), a.as_ref(), c.as_mut()).unwrap();
                    assert!(!p && sc == 1.0);
                    let (os, oa) = if lt {
                        (s.transpose().to_owned(), a.transpose().to_owned())
                    } else {
                        (s.clone(), (*a).clone())
                    };
                    let r: Mat<f64> = if discr {
                        os.transpose() * &c * &oa - &c - &c0
                    } else {
                        os.transpose() * &c + &c * &oa - &c0
                    };
                    assert!(r.norm_max() < 1e-12, "{discr} {lt} {}", r.norm_max());
                }
            }
        }
        let mut c = Mat::<f64>::zeros(5, 3);
        assert!(sb03or(false, false, s.as_ref(), Mat::<f64>::zeros(3, 3).as_ref(), c.as_mut()).is_err());
    }
}
