//! SG03BW: generalized Sylvester equation with N = 1 or 2 (SSS-SG03BW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb02::{mb02uu, mb02uv};
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Result of [`sg03bw`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sg03bw {
    /// Scale factor in (0, 1] set to avoid overflow in `X`.
    pub scale: f64,
    /// Fortran INFO = 1: the equation is (nearly) singular; perturbed values were used.
    pub perturbed: bool,
}

/// SG03BW: solve `A' X C + E' X D = scale Y` (`Trans::No`) or
/// `A X C' + E X D' = scale Y` (`Trans::Yes`) for the M-by-N matrix `X`
/// (N = 1 or 2), with `A - lambda E` in generalized real Schur form.
/// On entry `x` holds `Y`; on exit `X`.
///
/// Purpose: Small Sylvester kernel for the SG03 Cholesky-factor Lyapunov solvers.
/// Rationale: Faithful block substitution with Kronecker systems solved by MB02UV/MB02UU so perturbation and scaling match the Fortran.
/// Reference: Req: SSS-SG03BW, plans/20261218_173616_complete-slicot-port.md
pub fn sg03bw(
    trans: Trans,
    a: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    mut x: MatMut<'_, f64>,
) -> Result<Sg03bw> {
    let m = a.nrows();
    let n = c.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if n != 1 && n != 2 {
        return Err(Error::IllegalArgument("N"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if e.nrows() != m || e.ncols() != m {
        return Err(Error::IllegalArgument("E"));
    }
    if d.nrows() != n || d.ncols() != n {
        return Err(Error::IllegalArgument("D"));
    }
    if x.nrows() != m || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    let mut res = Sg03bw { scale: 1.0, perturbed: false };
    if m == 0 {
        return Ok(res);
    }
    let notrns = matches!(trans, Trans::No);

    // 0-based block rows ma..=me.
    let mut solve = |ma: usize, mb: usize, x: &mut MatMut<'_, f64>| -> Result<()> {
        let dim = n * mb;
        let mut mat = Mat::<f64>::zeros(dim, dim);
        let mut rhs = vec![0.0; dim];
        for i in 0..mb {
            for j in 0..mb {
                // MAT = kron(C', A_blk') + kron(D', E_blk') for (1),
                // kron(C, A_blk) + kron(D, E_blk) for (2).
                let (av, ev) = if notrns {
                    (a[(ma + j, ma + i)], if j <= i { e[(ma + j, ma + i)] } else { 0.0 })
                } else {
                    (a[(ma + i, ma + j)], if j >= i { e[(ma + i, ma + j)] } else { 0.0 })
                };
                for p in 0..n {
                    for q in 0..n {
                        let (cv, dv) = if notrns { (c[(q, p)], d[(q, p)]) } else { (c[(p, q)], d[(p, q)]) };
                        mat[(p * mb + i, q * mb + j)] = cv * av + dv * ev;
                    }
                }
            }
            for p in 0..n {
                rhs[p * mb + i] = x[(ma + i, p)];
            }
        }
        let f = mb02uv(mat.as_mut())?;
        if f.info != 0 {
            res.perturbed = true;
        }
        let s1 = mb02uu(mat.as_ref(), &mut rhs, &f.ipiv, &f.jpiv)?;
        if s1 != 1.0 {
            res.scale *= s1;
            for j in 0..n {
                for i in 0..m {
                    x[(i, j)] *= s1;
                }
            }
        }
        for i in 0..mb {
            for p in 0..n {
                x[(ma + i, p)] = rhs[p * mb + i];
            }
        }
        Ok(())
    };

    let mut tm = [[0.0f64; 2]; 2];
    if notrns {
        let mut me = 0usize; // 1-based end of last block
        while me != m {
            let ma = me; // 0-based start
            let mb = if ma + 1 == m || a[(ma + 1, ma)] == 0.0 { 1 } else { 2 };
            me = ma + mb;
            solve(ma, mb, &mut x)?;
            if me < m {
                for (cd, ae) in [(c, a), (d, e)] {
                    for i in 0..mb {
                        for j in 0..n {
                            tm[i][j] = (0..n).map(|p| x[(ma + i, p)] * cd[(p, j)]).sum();
                        }
                    }
                    for i in me..m {
                        for j in 0..n {
                            let s: f64 = (0..mb).map(|p| ae[(ma + p, i)] * tm[p][j]).sum();
                            x[(i, j)] -= s;
                        }
                    }
                }
            }
        }
    } else {
        let mut ma = m; // 0-based start of last block (exclusive end of next)
        while ma != 0 {
            let me = ma - 1;
            let mb = if me == 0 || a[(me, me - 1)] == 0.0 { 1 } else { 2 };
            ma = me + 1 - mb;
            solve(ma, mb, &mut x)?;
            if ma > 0 {
                for (cd, ae) in [(c, a), (d, e)] {
                    for i in 0..mb {
                        for j in 0..n {
                            tm[i][j] = (0..n).map(|p| x[(ma + i, p)] * cd[(j, p)]).sum();
                        }
                    }
                    for i in 0..ma {
                        for j in 0..n {
                            let s: f64 = (0..mb).map(|p| ae[(i, ma + p)] * tm[p][j]).sum();
                            x[(i, j)] -= s;
                        }
                    }
                }
            }
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pencil() -> (Mat<f64>, Mat<f64>) {
        let a = Mat::from_fn(5, 5, |i, j| {
            if j >= i {
                1.0 + ((3 * i + 7 * j) % 5) as f64 + if i == j { 2.0 } else { 0.0 }
            } else if (i, j) == (1, 0) {
                -1.5
            } else if (i, j) == (4, 3) {
                -0.7
            } else {
                0.0
            }
        });
        let e = Mat::from_fn(5, 5, |i, j| {
            if j > i {
                0.3 * (i + j) as f64 - 0.5
            } else if i == j {
                2.0 + i as f64
            } else {
                0.0
            }
        });
        (a, e)
    }

    fn check(trans: Trans, n: usize) {
        let (a, e) = pencil();
        let c = Mat::from_fn(n, n, |i, j| [[1.0, 0.5], [-0.4, 2.0]][i][j]);
        let d = Mat::from_fn(n, n, |i, j| [[3.0, 0.2], [0.0, 1.5]][i][j]);
        let y = Mat::from_fn(5, n, |i, j| 1.0 + i as f64 - 0.7 * j as f64);
        let mut x = y.clone();
        let r = sg03bw(trans, a.as_ref(), e.as_ref(), c.as_ref(), d.as_ref(), x.as_mut()).unwrap();
        assert!(!r.perturbed);
        let lhs = match trans {
            Trans::No => a.transpose() * &x * &c + e.transpose() * &x * &d,
            Trans::Yes => &a * &x * c.transpose() + &e * &x * d.transpose(),
        };
        for i in 0..5 {
            for j in 0..n {
                assert!((lhs[(i, j)] - r.scale * y[(i, j)]).abs() < 1e-11, "{i} {j}");
            }
        }
    }

    #[test]
    fn residuals() {
        for n in [1, 2] {
            check(Trans::No, n);
            check(Trans::Yes, n);
        }
    }

    #[test]
    fn bad_n() {
        let a = Mat::<f64>::identity(2, 2);
        let c = Mat::<f64>::identity(3, 3);
        let mut x = Mat::<f64>::zeros(2, 3);
        assert!(sg03bw(Trans::No, a.as_ref(), a.as_ref(), c.as_ref(), c.as_ref(), x.as_mut()).is_err());
    }
}
